#include <cmath>
#include <filesystem>
#include <iostream>
#include <mlx/mlx.h>
#include <numeric>
using namespace mlx::core;
using std::cerr;
using std::endl;
using std::exception;
using std::isfinite;
using std::runtime_error;
using std::stoi;
using std::string;
using std::to_string;
using std::unordered_map;
using std::vector;
using Vec = vector<array>;
using Map = unordered_map<string, array>;
constexpr int R = 16, H = 3072, D = 128;
Map w;
Vec params, mom, variance_state, grads_sum;
vector<string> keys;
vector<int> wrt;
string fingerprint;
int ntokens = 0;
int step = 0;
float loss_sum = 0;
void check(bool ok, const char *msg) {
  if (!ok)
    throw runtime_error(msg);
}
array bf(const array &a) { return astype(a, bfloat16); }
array fp(const array &a) { return astype(a, float32); }
array dense(const array &x, const array &weight) {
  return matmul(x, transpose(weight));
}
Vec forward(const Vec &a, int layer, int n) {
  string id = "model.layers." + to_string(layer) + ".";
  auto weight = [&](string key) -> const array & {
    return w.at(id + key + ".weight");
  };
  auto x = fast::rms_norm(a[0], weight("input_layernorm"), 1e-5f);
  auto attn = [&](const array &z, const string &name, int slot) {
    auto y = dense(z, weight("self_attn." + name + "_proj"));
    if (slot >= 0)
      y = y + dense(dense(z, bf(a[1 + 2 * slot])), bf(a[2 + 2 * slot])) *
                  array(2.f, bfloat16);
    return y;
  };
  auto heads = [&](const array &z, int h) {
    return transpose(reshape(z, {1, n, h, D}), {0, 2, 1, 3});
  };
  auto rope = [](const array &z) {
    return fast::rope(z, 128, false, 120000000.f, 1.f, 0);
  };
  auto q = rope(heads(attn(x, "q", 0), 48)),
       k = rope(heads(attn(x, "k", -1), 8));
  auto v = heads(attn(x, "v", 1), 8);
  // The vector kernel for <=8 queries cannot differentiate attention.
  // A partial accumulation window can have as little as one target.
  auto attention = [&]() {
    if (n > 8)
      return fast::scaled_dot_product_attention(q, k, v, 1.f / std::sqrt(128.f),
                                                -1, "causal");
    auto scores = matmul(reshape(fp(q), {1, 8, 6, n, 128}),
                         expand_dims(swapaxes(fp(k), -1, -2), 2)) *
                  array(1.f / std::sqrt(128.f));
    auto pos = arange(n);
    auto mask = greater_equal(reshape(pos, {n, 1}), pos);
    auto prob = softmax(where(mask, scores, array(-1e30f)), -1);
    return reshape(matmul(bf(prob), expand_dims(v, 2)), {1, 48, n, 128});
  };
  auto out = attention();
  auto z =
      a[0] + attn(reshape(transpose(out, {0, 2, 1, 3}), {n, 6144}), "o", 2);
  auto t = fast::rms_norm(z, weight("post_attention_layernorm"), 1e-5f);
  auto g = dense(t, weight("mlp.gate_proj"));
  return {z + dense(g * sigmoid(g) * dense(t, weight("mlp.up_proj")),
                    weight("mlp.down_proj"))};
}
array model(const Vec &train, const array &tokens, int n, bool grad) {
  auto hidden = take(w.at("model.embed_tokens.weight"), tokens, 0);
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < 22; ++i) {
      Vec args{hidden};
      args.insert(args.end(), train.begin() + 6 * i, train.begin() + 6 * i + 6);
      auto fn = [i, n](const Vec &args) { return forward(args, i, n); };
      hidden = (grad ? checkpoint(fn)(args) : fn(args)).front();
    }
    hidden = fast::rms_norm(hidden, w.at("model.norm.weight"), 1e-5f);
  }
  return fp(dense(hidden, w.at("lm_head.weight")));
}
extern "C" int setup(const char *recipe, const char *resume) {
  try {
    // Varying sequence lengths create many different allocation sizes.
    set_cache_limit(2ull << 30);
    set_memory_limit(20ull << 30);
    fingerprint = recipe;
    for (auto f : {"base/model-00001-of-00002.safetensors",
                   "base/model-00002-of-00002.safetensors"}) {
      auto [weights, md] = load_safetensors(f);
      for (auto &[k, a] : weights) {
        check(a.dtype() == bfloat16, "expected BF16");
        w.emplace(k, a);
      }
    }
    check(w.size() == 201, "wrong base");
    auto embeddings = w.at("model.embed_tokens.weight");
    check(sum(abs(fp(take(embeddings, array(166100), 0)))).item<float>() > 0,
          "BOS not supported");
    random::seed(4217);
    auto add = [&](string key, int out, int in) {
      keys.push_back(key + ".lora_A.weight");
      keys.push_back(key + ".lora_B.weight");
      params.push_back(
          random::normal({R, in}, 0.f, 1.f / std::sqrt((float)in)));
      params.push_back(zeros({out, R}, float32));
    };
    for (int i = 0; i < 22; i++) {
      auto p = "model.layers." + to_string(i) + ".self_attn.";
      add(p + "q_proj", 6144, H);
      add(p + "v_proj", 1024, H);
      add(p + "o_proj", H, 6144);
    }
    wrt.resize(params.size());
    iota(wrt.begin(), wrt.end(), 0);
    for (auto &a : params) {
      mom.push_back(zeros_like(a));
      variance_state.push_back(zeros_like(a));
    }
    if (*resume) {
      auto [data, md] = load_safetensors(resume);
      check(md.at("recipe") == fingerprint, "resume recipe mismatch");
      step = stoi(md.at("step"));
      check(step > 0, "bad step");
      for (int j : wrt) {
        auto k = keys[j];
        check(data.at(k).shape() == params[j].shape(), "bad shape");
        params[j] = data.at(k);
        mom[j] = data.at("m." + k);
        variance_state[j] = data.at("v." + k);
      }
    }
    Vec all = params;
    for (auto &[k, a] : w)
      all.push_back(a);
    all.insert(all.end(), mom.begin(), mom.end());
    all.insert(all.end(), variance_state.begin(), variance_state.end());
    eval(all);
    return step;
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return -1;
  }
}
extern "C" float micro(const uint32_t *buf, int n, bool train) {
  try {
    check(get_active_memory() < (22ull << 30), "active memory guard");
    array x(buf, {n}, uint32), y(buf + 1, {n, 1}, uint32);
    auto fn = [&](const Vec &a) -> Vec {
      auto logits = model(a, x, n, train);
      auto shifted = logits - stop_gradient(max(logits, -1, true));
      return {sum(log(sum(exp(shifted), -1, true)) -
                  take_along_axis(shifted, y, -1))};
    };
    if (!train)
      return fn(params)[0].item<float>() / n;
    auto [vals, grads] = value_and_grad(fn, wrt)(params);
    if (!grads_sum.empty())
      for (auto i : wrt)
        grads[i] = grads[i] + grads_sum[i];
    grads_sum = grads;
    grads.push_back(vals[0]);
    eval(grads);
    auto l = vals[0].item<float>();
    loss_sum += l;
    ntokens += n;
    return l / n;
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return NAN;
  }
}
extern "C" float update(float lr, float *gn) {
  try {
    array n(0.f);
    for (auto &g : grads_sum) {
      g = g / array((float)ntokens);
      n = n + sum(square(g));
    }
    *gn = sqrt(n).item<float>();
    check(isfinite(*gn) && *gn > 0 && isfinite(loss_sum) && lr > 0,
          "nonfinite gradient or loss");
    ++step;
    Vec all;
    for (int i : wrt) {
      auto g = grads_sum[i] / array(std::max(*gn, 1.f));
      mom[i] = mom[i] * array(.9f) + g * array(.1f);
      variance_state[i] =
          variance_state[i] * array(.95f) + square(g) * array(.05f);
      auto delta = (mom[i] / array(1.f - powf(.9f, step))) /
                   (sqrt(variance_state[i] / array(1.f - powf(.95f, step))) +
                    array(1e-8f));
      params[i] = params[i] * array(1.f - lr * .01f) - delta * array(lr);
      all.insert(all.end(), {params[i], mom[i], variance_state[i]});
    }
    eval(all);
    grads_sum.clear();
    cerr << "MLX step=" << step << " active_MiB=" << (get_active_memory() >> 20)
         << " cache_MiB=" << (get_cache_memory() >> 20)
         << " peak_MiB=" << (get_peak_memory() >> 20) << endl;
    reset_peak_memory();
    float value = loss_sum / ntokens;
    loss_sum = 0;
    ntokens = 0;
    return value;
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return NAN;
  }
}
extern "C" bool persist(const char *name, bool optimizer) {
  try {
    check(ntokens == 0, "incomplete update");
    Map data;
    for (auto i : wrt) {
      const auto &k = keys[i];
      data.emplace(k, params[i]);
      if (optimizer) {
        data.emplace("m." + k, mom[i]);
        data.emplace("v." + k, variance_state[i]);
      }
    }
    save_safetensors(name, data,
                     {{"step", to_string(step)},
                      {"recipe", fingerprint},
                      {"rank", "16"},
                      {"alpha", "32"}});
    return true;
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return false;
  }
}
