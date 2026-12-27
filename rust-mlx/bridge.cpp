// MLX C++ API boundary. The Rust side owns the tensor program and run policy.
#include <algorithm>
#include <cmath>
#include <mlx/distributed/ops.h>
#include <mlx/mlx.h>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
using namespace mlx::core;
using Arrays = std::vector<array>;

struct Op {
  const char *tag;
  int32_t x, y, z, d[5];
  float scalar;
};
struct State {
  Arrays w, m, v, grad;
  std::vector<std::string> names;
  SafetensorsLoad loaded;
  int step = 0;
  bool decode = false, mixed = false, recompute = false;
  std::optional<distributed::Group> group;
};

static thread_local std::string failure;
#define TRY try
#define END                                                                    \
  catch (const std::exception &e) {                                            \
    failure = e.what();                                                        \
    return failure.c_str();                                                    \
  }                                                                            \
  catch (...) {                                                                \
    return "Unknown MLX exception";                                            \
  }                                                                            \
  return nullptr

static Shape dims(const int32_t *d) {
  Shape s;
  for (int i = 0; i < 5 && d[i]; ++i)
    s.push_back(d[i]);
  return s;
}

static array op(const Op &o, const Arrays &v, const Arrays &w,
                const array &input, int last, bool masked, bool mixed) {
  std::string_view tag(o.tag);
  auto d = o.d;
  if (tag == "param")
    return w.at(d[0]);
  if (tag == "input")
    return input;
  if (tag == "const")
    return array(o.scalar);
  if (tag == "range")
    return arange(d[0]);
  if (tag == "eye")
    return eye(d[0]);
  if (tag == "zeros")
    return zeros(dims(d));
  auto &x = v.at(o.x);
  auto &y = v.at(o.y);
  if (tag == "add")
    return x + y;
  if (tag == "sub")
    return x - y;
  if (tag == "mul")
    return x * y;
  if (tag == "div")
    return x / y;
  if (tag == "linear") {
    if (mixed)
      return astype(matmul(astype(x, bfloat16), transpose(astype(y, bfloat16))),
                    float32);
    return matmul(x, transpose(y));
  }
  if (tag == "mm")
    return matmul(x, y);
  if (tag == "view")
    return reshape(x, dims(d));
  if (tag == "swap")
    return swapaxes(x, d[0], d[1]);
  if (tag == "slice") {
    auto end = x.shape();
    Shape begin(end.size(), 0);
    int axis = d[0] < 0 ? d[0] + int(x.ndim()) : d[0];
    begin[axis] = d[1];
    end[axis] = d[1] + d[2];
    return slice(x, begin, end);
  }
  if (tag == "sum")
    return sum(x, d[0]);
  if (tag == "mean")
    return mean(x, d[0]);
  if (tag == "cat")
    return concatenate({x, y}, d[0]);
  if (tag == "sigmoid")
    return sigmoid(x);
  if (tag == "exp")
    return exp(x);
  if (tag == "neg_softplus")
    return -logaddexp(x, array(0.f));
  if (tag == "cumsum")
    return cumsum(x, d[0]);
  if (tag == "tril")
    return tril(x, d[0]);
  if (tag == "normalized")
    return x * rsqrt(maximum(sum(square(x), -1, true), array(1e-24f)));
  if (tag == "rms")
    return fast::rms_norm(x, y, 1e-6f);
  if (tag == "rope")
    return fast::rope(x, x.shape(-1), false, 10000.f, float(d[0]), 0);
  if (tag == "order")
    return stop_gradient(argsort(x, -1));
  if (tag == "relu")
    return maximum(x, array(0.f));
  if (tag == "repeat")
    return repeat(x, d[0], d[1]);
  if (tag == "softmax")
    return softmax(x, -1, true);
  if (tag == "ge")
    return greater_equal(x, y);
  if (tag == "boundary")
    return masked ? zeros(input.shape()) : astype(equal(x, array(2)), float32);
  if (tag == "same")
    return equal(x, y);
  if (tag == "eq")
    return astype(equal(x, y), float32);
  if (tag == "where")
    return where(x, y, v.at(o.z));
  if (tag == "block_end")
    return x * 4 + 3;
  if (tag == "block")
    return floor_divide(x, array(4));
  if (tag == "done")
    return floor_divide(x + 1, array(4));
  if (tag == "div2")
    return floor_divide(x, array(uint32_t(2)));
  if (tag == "take")
    return take(x, y, 0);
  if (tag == "gather")
    return take_along_axis(x, y, -1);
  if (tag == "inverse")
    return stop_gradient(
        put_along_axis(zeros_like(x), x, arange(int(x.size()), uint32), 0));
  if (tag == "routed") {
    auto dtype = mixed ? bfloat16 : float32;
    return astype(gather_mm(astype(x, dtype),
                            swapaxes(astype(y, dtype), -1, -2), std::nullopt,
                            v.at(o.z), true),
                  float32);
  }
  if (tag == "begin_layer" || tag == "end_layer")
    return x;
  if (tag == "last")
    return take(x, array(last), 1);
  throw std::runtime_error("unknown MLX op " + std::string(tag));
}

// Rematerialise one layer. Only the incoming streams, auxiliary loss and
// this layer's parameters need derivatives. Document masks are constants.
static size_t layer(const Op *ops, size_t start, size_t n, Arrays &v,
                    const Arrays &w, const array &input, bool masked,
                    bool mixed) {
  size_t end = start + 1;
  while (end < n && std::string_view(ops[end].tag) != "end_layer")
    ++end;
  if (end == n)
    throw std::runtime_error("unterminated layer");
  const auto &in = ops[start];
  Arrays args{v.at(in.x), v.at(in.y)};
  std::unordered_map<int, int> slots{{in.x, 0}, {in.y, 1}};
  Arrays prefix{input, input};
  // Compact external references so the backward closure never captures v.
  const int first = int(start + 1);
  for (size_t i = start + 1; i < end; ++i)
    for (int id : {ops[i].x, ops[i].y, ops[i].z})
      if (id < first && !slots.contains(id)) {
        slots[id] = int(prefix.size());
        prefix.push_back(v.at(id));
      }
  auto index = [&](int id) {
    return id < first ? slots.at(id) : int(prefix.size()) + id - first;
  };
  std::vector<Op> program(ops + first, ops + end);
  for (auto &o : program) {
    o.x = index(o.x);
    o.y = index(o.y);
    o.z = index(o.z);
    if (std::string_view(o.tag) == "param") {
      args.push_back(w.at(o.d[0]));
      o.d[0] = int(args.size() - 1);
    }
  }
  int x = index(ops[end].x), y = index(ops[end].y);
  auto run = [program = std::move(program), prefix = std::move(prefix), input,
              x, y, masked, mixed](const Arrays &a) {
    Arrays local = prefix;
    local.reserve(local.size() + program.size());
    local[0] = a[0];
    local[1] = a[1];
    for (auto &o : program)
      local.push_back(op(o, local, a, input, -1, masked, mixed));
    return Arrays{local.at(x), local.at(y)};
  };
  auto result = checkpoint(std::move(run))(args);
  v.resize(end + 1, input);
  v.at(ops[end].x) = result.at(0);
  v.at(ops[end].y) = result.at(1);
  return end;
}

// Coalesce small tensors in parameter order, after local accumulation and
// before clipping. Large matrices travel alone without an extra concatenate.
static void reduce_tensors(State *s, Arrays &tensors, bool broadcast) {
  if (!s->group)
    return;
  for (size_t begin = 0; begin < tensors.size();) {
    Arrays parts;
    size_t end = begin, bytes = 0;
    while (end < tensors.size()) {
      auto &g = tensors[end];
      if (end > begin && bytes + g.nbytes() > (32u << 20))
        break;
      bytes += g.nbytes();
      parts.push_back(reshape(g, {-1}));
      ++end;
    }
    auto flat = parts.size() == 1 ? parts[0] : concatenate(parts, 0);
    if (broadcast && s->group->rank() != 0)
      flat = zeros_like(flat);
    auto reduced = distributed::all_sum(flat, s->group);
    if (!broadcast)
      reduced = reduced / float(s->group->size());
    eval(reduced);
    int offset = 0;
    for (size_t i = begin; i < end; ++i) {
      auto &g = tensors[i];
      int next = offset + int(g.size());
      g = reshape(slice(reduced, {offset}, {next}), g.shape());
      offset = next;
    }
    begin = end;
  }
}

extern "C" {
const char *open_model(State **ptr, uint64_t seed, const char *file,
                       const char *expected, int *step, bool decode) {
  TRY {
    if (!metal::is_available())
      throw std::runtime_error("MLX Metal GPU unavailable");
    set_default_device(Device::gpu);
    set_cache_limit(2ull << 30);
    random::seed(seed);
    auto s = std::make_unique<State>();
    s->decode = decode;
    if (*file) {
      s->loaded = load_safetensors(file);
      if (s->loaded.first.empty())
        throw std::runtime_error("empty SafeTensors file");
      auto &meta = s->loaded.second;
      if (*expected) {
        if (meta.at("recipe") != expected)
          throw std::runtime_error("checkpoint recipe mismatch");
        s->step = std::stoi(meta.at("step"));
      }
    }
    *step = s->step;
    *ptr = s.release();
  }
  END;
}
const char *configure(State *s, bool mixed, bool recompute, const char *backend,
                      int *rank, int *world) {
  TRY {
    s->mixed = mixed;
    s->recompute = recompute;
    if (*backend) {
      s->group = distributed::init(true, backend);
      *rank = s->group->rank();
      *world = s->group->size();
      if (*world < 2)
        throw std::runtime_error("distributed mode requires multiple workers");
    }
  }
  END;
}
const char *agree(State *s, const int32_t *digest) {
  TRY {
    if (s->group) {
      auto local = array(digest, {32}, int32);
      auto peers = distributed::all_gather(local, s->group);
      if (!all(equal(reshape(peers, {-1, 32}), local)).item<bool>())
        throw std::runtime_error(
            "workers disagree on recipe, checkpoint or step");
    }
  }
  END;
}
// Reproduce rank zero's initial weights even across different GPU generations.
const char *broadcast_initial(State *s) {
  TRY { reduce_tensors(s, s->w, true); }
  END;
}
const char *mean_metrics(State *s, float *metrics) {
  TRY {
    if (s->group) {
      auto values =
          distributed::all_sum(array(metrics, {2}, float32), s->group) /
          float(s->group->size());
      eval(values);
      std::copy_n(values.data<float>(), 2, metrics);
    }
  }
  END;
}
void close_model(State *s) { delete s; }
const char *parameter(State *s, const char *name, const int32_t *axes,
                      float stdev) {
  TRY {
    Shape shape = dims(axes);
    auto &loaded = s->loaded.first;
    auto get = [&](std::string key) {
      auto it = loaded.find(key);
      if (it == loaded.end() || it->second.shape() != shape ||
          it->second.dtype() != float32)
        throw std::runtime_error("missing or invalid tensor " + key);
      return it->second;
    };
    auto w = !loaded.empty() ? get(name)
             : stdev == 0    ? ones(shape)
                             : random::normal(shape, 0.f, stdev);
    s->names.emplace_back(name);
    s->w.push_back(w);
    if (s->decode)
      return nullptr;
    s->m.push_back(s->step ? get(std::string("adam_m.") + name)
                           : zeros_like(w));
    s->v.push_back(s->step ? get(std::string("adam_v.") + name)
                           : zeros_like(w));
  }
  END;
}
const char *ready(State *s) {
  TRY {
    s->loaded = {};
    eval(s->w);
  }
  END;
}
const char *save_weights(State *s, const char *path, const char *config) {
  TRY {
    SafetensorsLoad out;
    for (size_t i = 0; i < s->w.size(); ++i)
      out.first.emplace(s->names[i], s->w[i]);
    out.second = {{"config", config}};
    save_safetensors(path, std::move(out.first), out.second);
  }
  END;
}
const char *save_state(State *s, const char *path, const char *recipe) {
  TRY {
    SafetensorsLoad out;
    for (size_t i = 0; i < s->w.size(); i++) {
      auto &key = s->names[i];
      out.first.emplace(key, s->w[i]);
      out.first.emplace("adam_m." + key, s->m[i]);
      out.first.emplace("adam_v." + key, s->v[i]);
    }
    out.second = {{"step", std::to_string(s->step)}, {"recipe", recipe}};
    save_safetensors(path, std::move(out.first), out.second);
  }
  END;
}
// last >= 0 requests only the next-token distribution. Otherwise compute loss,
// accumulating gradients if scale > 0. Always evaluate before returning to
// Rust.
const char *execute(State *s, const Op *ops, size_t n, const int32_t *tokens,
                    const int32_t *labels, int batch, int time, int last,
                    float scale, bool masked, float *out) {
  TRY {
    auto input = array(tokens, {batch, time}, int32);
    auto graph = [&](const Arrays &w) -> Arrays {
      Arrays v;
      v.reserve(n);
      for (size_t i = 0; i + 1 < n; ++i) {
        if (s->recompute && scale > 0 &&
            std::string_view(ops[i].tag) == "begin_layer")
          i = layer(ops, i, n, v, w, input, masked, s->mixed);
        else
          v.push_back(op(ops[i], v, w, input, last, masked, s->mixed));
      }
      auto &result = ops[n - 1];
      auto logits = v.at(result.x);
      if (last >= 0)
        return {logits};
      auto aux = v.at(result.y);
      auto targets = array(labels, {batch, time}, int32);
      if (masked) {
        auto mask = astype(targets >= 0, float32);
        auto losses = fast::cross_entropy(logits, maximum(targets, array(0)));
        auto ce = sum(losses * mask) / sum(mask);
        return {ce * scale, ce, aux};
      }
      auto ce = mean(fast::cross_entropy(logits, targets));
      return {(ce + aux * 0.01f) * scale, ce, aux};
    };
    Arrays values;
    if (scale > 0) {
      std::vector<int> wrt(s->w.size());
      std::iota(wrt.begin(), wrt.end(), 0);
      auto result = value_and_grad(graph, wrt)(s->w);
      values = std::move(result.first);
      auto &grads = result.second;
      if (s->grad.empty())
        s->grad = std::move(grads);
      else
        for (size_t i = 0; i < grads.size(); ++i)
          s->grad[i] = s->grad[i] + grads[i];
      Arrays all = s->grad;
      all.push_back(values[1]);
      all.push_back(values[2]);
      eval(all);
    } else
      values = graph(s->w);
    if (last >= 0) {
      auto a = contiguous(values[0]);
      if (a.size() != 50000 || a.dtype() != float32)
        throw std::runtime_error("wrong logits shape");
      eval(a);
      std::copy_n(a.data<float>(), a.size(), out);
    } else {
      out[0] = values.at(1).item<float>();
      out[1] = values.at(2).item<float>();
    }
  }
  END;
}
const char *update(State *s, float lr, bool protect_embedding, float *stats) {
  TRY {
    if (s->grad.empty() && s->group)
      for (auto &w : s->w)
        s->grad.push_back(zeros_like(w));
    reduce_tensors(s, s->grad, false);
    Arrays squares;
    for (auto &g : s->grad)
      squares.push_back(sum(square(g)));
    auto norm = sqrt(sum(stack(squares)));
    float magnitude = norm.item<float>();
    if (!std::isfinite(magnitude))
      throw std::runtime_error("nonfinite gradient");
    auto clip = array(std::min(1.f, 1.f / (magnitude + 1e-6f)));
    ++s->step;
    float corr1 = 1 - std::pow(0.9, s->step),
          corr2 = 1 - std::pow(0.95, s->step);
    Arrays result;
    for (size_t i = 0; i < s->w.size(); i++) {
      auto g = s->grad.at(i) * clip;
      auto m = s->m[i] * 0.9f + g * 0.1f;
      auto v = s->v[i] * 0.95f + square(g) * 0.05f;
      s->m[i] = m;
      s->v[i] = v;
      auto wd =
          protect_embedding && s->names[i] == "embed.weight" ? 0.f : 0.01f;
      s->w[i] = s->w[i] * (1.f - wd * lr) -
                (lr / corr1) * m / (sqrt(v / corr2) + 1e-8f);
      result.insert(result.end(), {m, v, s->w[i]});
    }
    eval(result);
    s->grad.clear();
    stats[0] = magnitude;
    stats[1] = float(get_peak_memory()) / 1073741824.f;
  }
  END;
}
}
