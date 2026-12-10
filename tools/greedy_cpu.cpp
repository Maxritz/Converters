#include <cstdlib>
// Single-sequence CPU greedy decoding with a verified suffix-copy draft.
#include "llama.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string_view>
#include <vector>

struct Block { int pos; std::vector<llama_token> input; };

struct Result {
    std::vector<llama_token> tokens;
    size_t checkpoint_bytes = 0;
    int replay_calls = 0;
    int latent_checked = 0, latent_skipped = 0;
    int calls = 0, proposed = 0, accepted = 0, rollbacks = 0;
    bool eos = false;
    std::vector<Block> blocks;
    double ms = 0, prefill_ms = 0;
    double save_ms = 0, verify_ms = 0, replay_ms = 0;
};

static std::vector<llama_token> draft(const std::vector<llama_token> & history, int limit) {
    int n = history.size();
    for (int width = std::min(4, n - 1); width >= 2; --width) {
        for (int start = n - width - 1; start >= 0; --start) {
            if (std::equal(history.end() - width, history.end(), history.begin() + start)) {
                int first = start + width;
                return {history.begin() + first, history.begin() + first + std::min(limit, n - first)};
            }
        }
    }
    return {};
}

// Exact short-period detection: require three complete observed cycles.
static std::vector<llama_token> periodic_draft(const std::vector<llama_token> & h, int limit) {
    const int n = h.size();
    for (int p = 1; p <= std::min(16, n/3); ++p) {
        if (!std::equal(h.end()-3*p, h.end()-p, h.end()-2*p)) continue;
        std::vector<llama_token> result;
        for (int i = 0; i < limit; ++i) result.push_back(h[n-p+i%p]);
        return result;
    }
    return {};
}

// Variable-order Markov backoff over committed observations only.
static std::vector<llama_token> markov_draft(const std::vector<llama_token> & h, int limit) {
    auto context = h;
    std::vector<llama_token> result;
    while (static_cast<int>(result.size()) < limit) {
        bool found = false;
        for (int width = std::min<int>(8, context.size()); width >= 2; --width) {
            std::map<llama_token, int> votes;
            int total = 0;
            for (int i = std::max(0, static_cast<int>(h.size())-256); i+width < static_cast<int>(h.size()); ++i) {
                if (!std::equal(context.end()-width, context.end(), h.begin()+i)) continue;
                ++votes[h[i+width]];
                ++total;
            }
            if (total < 2) continue;
            auto best = std::max_element(votes.begin(), votes.end(), [](const auto & a, const auto & b) {
                return a.second < b.second;
            });
            if (best->second * 4 < total * 3) break;
            result.push_back(best->first);
            context.push_back(best->first);
            found = true;
            break;
        }
        if (!found) break;
    }
    return result;
}

// Suffix index: each context stores an ordered continuation trie.
struct TrieNode {
    int visits = 0;
    std::map<llama_token, TrieNode> children;
    void insert(const std::vector<llama_token> & path) {
        auto * node = this;
        for (auto token : path) { node = &node->children[token]; ++node->visits; }
    }
};
using Index = std::map<std::vector<llama_token>, TrieNode>;
using PhraseBook = std::map<std::vector<llama_token>, std::vector<std::vector<llama_token>>>;

static std::vector<llama_token> trie_draft(Index & index, size_t & indexed,
        const std::vector<llama_token> & history, int limit, int depth, const PhraseBook & book, int confidence = 0, bool partial = false) {
    // Update only from accepted history, never from speculative KV entries.
    // In partial mode insert shorter recent paths as an ephemeral lookup
    // overlay. The durable trie still counts each full occurrence once.
    while (indexed + depth <= history.size()) {
        if (indexed >= 2) {
            std::vector<llama_token> path(history.begin() + indexed, history.begin() + indexed + depth);
            for (size_t width = 2; width <= std::min<size_t>(4, indexed); ++width) {
                index[{history.begin() + indexed - width, history.begin() + indexed}].insert(path);
            }
        }
        ++indexed;
    }
    for (size_t width = std::min<size_t>(4, history.size()); width >= 2; --width) {
        if (confidence && width < static_cast<size_t>(confidence)) break;
        std::vector<llama_token> key(history.end() - width, history.end());
        auto it = index.find(key);
        TrieNode overlay;
        if (partial) {
            if (it != index.end()) overlay = it->second;
            for (size_t first = std::max(indexed, width); first < history.size(); ++first) {
                if (!std::equal(key.begin(), key.end(), history.begin() + first - width)) continue;
                overlay.insert({history.begin() + first, history.end()});
            }
        }
        auto prior = book.find(key);
        if (it == index.end() && prior == book.end() && overlay.children.empty()) continue;
        const TrieNode * node = partial ? &overlay : (it == index.end() ? nullptr : &it->second);
        std::vector<llama_token> path;
        for (int i = 0; i < limit; ++i) {
            std::map<llama_token, int> scores;
            if (node) for (const auto & [token, child] : node->children) scores[token] = 4 * child.visits;
            if (prior != book.end()) for (const auto & candidate : prior->second) {
                if (candidate.size() > path.size() && std::equal(path.begin(), path.end(), candidate.begin())) {
                    auto & score = scores[candidate[i]];
                    if (score % 4 == 0) ++score;  // one quarter of an observed vote
                }
            }
            if (scores.empty() || (confidence && scores.size() != 1)) break;
            auto best = std::max_element(scores.begin(), scores.end(), [](const auto & a, const auto & b) {
                return a.second < b.second;
            })->first;
            path.push_back(best);
            if (node) {
                auto child = node->children.find(best);
                node = child == node->children.end() ? nullptr : &child->second;
            }
        }
        if (path.size() >= (confidence ? 2u : 1u)) return path;
    }
    return {};
}

static void configure_test_kv(llama_context_params & params) {
    if (const char * threads = std::getenv("C60_THREADS")) {
        const int n = std::atoi(threads);
        if (n > 0) params.n_threads = params.n_threads_batch = n;
    }
#ifdef C60_HAVE_ROT4
    if (const char * codec = std::getenv("LLAMA_TEST_KV_CODEC")) {
        const std::string_view mode(codec);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.type_k = GGML_TYPE_Q8_0;
        if (mode == "q8") params.type_v = GGML_TYPE_Q8_0;
        else if (mode == "v-only") params.type_v = GGML_TYPE_ROT4_KV;
        else throw std::runtime_error("unsupported test KV codec");
    }
#endif
}

static Result generate(llama_model * model, const std::vector<llama_token> & prompt, int count, int block, int max_block, bool serial, bool trie, const PhraseBook & book, bool audit = false, const std::vector<int> & taala = {}, bool checkpoint = false, int policy_min = -1, double latent_threshold = -2) {
    auto params = llama_context_default_params();
    params.n_ctx = prompt.size() + count;
    params.n_batch = std::max<int>(prompt.size(), max_block);
    params.n_ubatch = serial ? 1 : params.n_batch;
    const bool latent_gate = latent_threshold >= -1;
    params.embeddings = latent_gate;
    if (latent_gate) params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.n_threads = params.n_threads_batch = 4;
    configure_test_kv(params);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) throw std::runtime_error("context initialization failed");
    auto batch = llama_batch_init(params.n_batch, 0, 1);
    struct BatchGuard { llama_batch & b; ~BatchGuard() { llama_batch_free(b); } } guard{batch};
    auto decode = [&](const std::vector<llama_token> & tokens, int start, bool all_logits) {
        batch.n_tokens = tokens.size();
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = tokens[i];
            batch.pos[i] = start + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = all_logits || i + 1 == batch.n_tokens;
        }
        if (llama_decode(ctx.get(), batch)) throw std::runtime_error("decode failed");
    };
    const auto * vocab = llama_model_get_vocab(model);
    auto greedy = [&](int i) -> llama_token {
        const float * logits = llama_get_logits_ith(ctx.get(), i);
        if (!logits) throw std::runtime_error("missing logits");
        return std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits;
    };
    const auto prefill_start = std::chrono::steady_clock::now();
    decode(prompt, 0, false);
    auto next = greedy(-1);
    const int width = llama_model_n_embd_out(model);
    std::vector<std::vector<float>> latents(params.n_ctx);
    auto remember = [&](int pos, int row) {
        if (!latent_gate) return;
        const float * h = llama_get_embeddings_ith(ctx.get(), row);
        if (!h) throw std::runtime_error("backend did not expose output hidden state");
        latents.at(pos).assign(h, h + width);
    };
    remember(prompt.size() - 1, -1);
    Result result;
    result.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-prefill_start).count();
    auto history = prompt;
    Index index;
    size_t indexed = 0;
    const char * min_match = std::getenv("TRIE_MIN_MATCH");
    const int confidence = policy_min >= 0 ? policy_min : (min_match ? std::atoi(min_match) : 0);
    int cooldown = 0;
    const char * breaker_env = std::getenv("TRIE_BREAKER");
    const int breaker = breaker_env ? std::atoi(breaker_env) : 0;
    int adaptive_cap = 2;
    const char * proposer_env = std::getenv("TRIE_PROPOSER");
    const std::string_view proposer = proposer_env ? proposer_env : "default";
    if (proposer != "default" && proposer != "suffix" && proposer != "period" &&
        proposer != "markov" && proposer != "consensus") throw std::runtime_error("unknown proposer");
    const bool index_partial = std::getenv("TRIE_PARTIAL_INDEX") != nullptr;
    const bool adaptive = std::getenv("TRIE_ADAPTIVE") != nullptr;
    const auto state_flags = std::getenv("TRIE_DEVICE_CHECKPOINT")
        ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
    auto elapsed = [](auto start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    std::vector<uint8_t> saved;
    const auto begin = std::chrono::steady_clock::now();
    while (static_cast<int>(result.tokens.size()) < count) {
        if (llama_vocab_is_eog(vocab, next)) { result.eos = true; break; }
        const int pos = history.size();
        history.push_back(next);
        result.tokens.push_back(next);
        int limit = std::min(block - 1, count - static_cast<int>(result.tokens.size()));
        if (breaker > 0 && result.rollbacks >= breaker) limit = 0;
        if (adaptive) limit = std::min(limit, adaptive_cap);
        // Anchor phase to the committed output position, not attempts or rejected KV.
        if (!taala.empty()) limit = std::min(limit, taala[(result.tokens.size() - 1) % taala.size()]);
        if (static_cast<int>(result.tokens.size()) == count) break;
        if (cooldown > 0) { --cooldown; limit = 0; }
        std::vector<llama_token> suffix;
        if (limit) {
            if (proposer == "period") suffix = periodic_draft(history, limit);
            else if (proposer == "markov") suffix = markov_draft(history, limit);
            else if (proposer == "suffix" || !trie) suffix = draft(history, limit);
            else {
                suffix = trie_draft(index, indexed, history, limit, block - 1, book, confidence, index_partial);
                if (proposer == "consensus") {
                    auto other = markov_draft(history, limit);
                    const auto agreed = std::mismatch(suffix.begin(), suffix.end(), other.begin(), other.end()).first;
                    suffix.erase(agreed, suffix.end());
                }
            }
        }
        auto eos = std::find_if(suffix.begin(), suffix.end(), [&](auto token) { return llama_vocab_is_eog(vocab, token); });
        suffix.erase(eos, suffix.end());
        if (latent_gate && !suffix.empty() && history.size() >= 4) {
            ++result.latent_checked;
            // Retrieve an earlier observed future only when its latent context
            // resembles the current one. The target remains the verifier.
            const auto & current = latents.at(pos - 1);
            bool matched = false;
            for (int old = pos - 1 - static_cast<int>(suffix.size()); old >= 3; --old) {
                if (latents[old - 1].empty() || history[old] != next ||
                    !std::equal(history.end()-4, history.end(), history.begin()+old-3) ||
                    !std::equal(suffix.begin(), suffix.end(), history.begin()+old+1)) continue;
                double dot = 0, xx = 0, yy = 0;
                for (int k = 0; k < width; ++k) {
                    const double x = current[k], y = latents[old - 1][k];
                    dot += x*y; xx += x*x; yy += y*y;
                }
                if (xx > 0 && yy > 0 && dot / std::sqrt(xx*yy) >= latent_threshold) { matched = true; break; }
            }
            if (!matched) { suffix.clear(); ++result.latent_skipped; }
        }
        std::vector<llama_token> work{next};
        work.insert(work.end(), suffix.begin(), suffix.end());
        if (checkpoint && !suffix.empty()) {
            const auto start = std::chrono::steady_clock::now();
            saved.resize(llama_state_seq_get_size_ext(ctx.get(), 0, state_flags));
            if (saved.empty() || llama_state_seq_get_data(ctx.get(), saved.data(), saved.size(), 0) != saved.size()) {
                throw std::runtime_error("sequence checkpoint failed");
            }
            result.checkpoint_bytes += saved.size();
            result.save_ms += elapsed(start);
        }
        if (audit) result.blocks.push_back({pos, work});
        const auto verify_start = std::chrono::steady_clock::now();
        decode(work, pos, true);
        ++result.calls;
        result.proposed += suffix.size();
        size_t j = 0;
        for (; j < suffix.size(); ++j) {
            if (greedy(j) != suffix[j]) break;
            history.push_back(suffix[j]);
            result.tokens.push_back(suffix[j]);
            ++result.accepted;
        }
        for (size_t k = 0; k <= j; ++k) remember(pos + k, k);
        next = greedy(j);
        if (!suffix.empty()) {
            result.verify_ms += elapsed(verify_start);
            if (adaptive) adaptive_cap = j == suffix.size() ? std::min(block - 1, adaptive_cap * 2)
                                                           : std::max(2, adaptive_cap / 2);
        }
        if (j < suffix.size()) {
            const auto replay_start = std::chrono::steady_clock::now();
            if (checkpoint) {
                if (llama_state_seq_set_data_ext(ctx.get(), saved.data(), saved.size(), 0, state_flags) != saved.size()) {
                    throw std::runtime_error("sequence checkpoint restore failed");
                }
                for (size_t k = 0; k <= j; ++k) {
                    decode({work[k]}, pos + k, true);
                    remember(pos + k, 0);
                    ++result.replay_calls;
                }
                next = greedy(0);
            } else if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, history.size(), -1)) {
                throw std::runtime_error("KV rollback unsupported by target");
            }
            result.replay_ms += elapsed(replay_start);
            ++result.rollbacks;
            if (confidence) cooldown = 8;
        }
    }
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

// Fresh context, same prompt and accepted prefix, no rejected tokens or rollback.
static llama_token clean_probe(llama_model * model, const std::vector<llama_token> & prompt,
                               const std::vector<llama_token> & prefix, const Block & block,
                               int logit_pos, bool batched, int max_block, int count) {
    auto params = llama_context_default_params();
    params.n_ctx = prompt.size() + count;
    params.n_batch = params.n_ubatch = std::max<int>(prompt.size(), max_block);
    params.n_threads = params.n_threads_batch = 4;
    configure_test_kv(params);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) throw std::runtime_error("audit context initialization failed");
    auto batch = llama_batch_init(params.n_batch, 0, 1);
    struct Guard { llama_batch & b; ~Guard() { llama_batch_free(b); } } guard{batch};
    auto run = [&](const llama_token * tokens, int n, int pos, bool all_logits = true) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = tokens[j]; batch.pos[j] = pos + j; batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0; batch.logits[j] = all_logits || j + 1 == n;
        }
        if (llama_decode(ctx.get(), batch)) throw std::runtime_error("audit decode failed");
    };
    run(prompt.data(), prompt.size(), 0, false);
    for (int pos = prompt.size(); pos < block.pos; ++pos) run(&prefix.at(pos), 1, pos);
    if (batched) run(block.input.data(), block.input.size(), block.pos);
    else for (int i = 0; i <= logit_pos - block.pos; ++i) run(&block.input.at(i), 1, block.pos + i);
    const auto * logits = llama_get_logits_ith(ctx.get(), batched ? logit_pos - block.pos : 0);
    if (!logits) throw std::runtime_error("audit logits missing");
    return std::max_element(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model))) - logits;
}

int main(int argc, char ** argv) {
    bool serial = false, trie = false, audit = false, checkpoint = false;
    PhraseBook book;
    bool embedded = false;
    double latent_threshold = -2;
    int policy_min = -1;
    std::vector<int> taala;
    if (argc < 5) { std::cerr << "Usage: greedy_cpu MODEL PROMPT TOKENS BLOCK [--serial-ubatch] [--trie] [--raaga BOOK] [--taala CAPS] [--checkpoint] [--audit] [--embedded-policy] [--latent-gate COSINE]\n"; return 2; }
    for (int i = 5; i < argc; ++i) {
        std::string_view flag(argv[i]);
        if (flag == "--serial-ubatch") serial = true;
        else if (flag == "--trie") trie = true;
        else if (flag == "--latent-gate" && i + 1 < argc) {
            char * end = nullptr;
            const char * value = argv[++i];
            latent_threshold = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(latent_threshold) || latent_threshold < -1 || latent_threshold > 1) return 2;
        }
        else if (flag == "--embedded-policy") embedded = true;
        else if (flag == "--audit") audit = true;
        else if (flag == "--checkpoint") checkpoint = true;
        else if (flag == "--taala" && i + 1 < argc && taala.empty()) {
            std::string_view caps(argv[++i]);
            while (true) {
                auto comma = caps.find(',');
                auto part = caps.substr(0, comma);
                int cap = 0;
                auto parsed = std::from_chars(part.data(), part.data() + part.size(), cap);
                if (parsed.ec != std::errc{} || parsed.ptr != part.data() + part.size() || cap < 0 || cap > 31) return 2;
                taala.push_back(cap);
                if (comma == std::string_view::npos) break;
                caps.remove_prefix(comma + 1);
            }
        }
        else if (flag == "--raaga" && i + 1 < argc) {
            trie = true;
            std::ifstream input(argv[++i]);
            if (!input) return 2;
            int n, m;
            while (input >> n) {
                if (n < 2 || n > 4) return 2;
                std::vector<llama_token> key(n);
                for (auto & t : key) if (!(input >> t) || t < 0) return 2;
                if (!(input >> m) || m < 1 || m > 31) return 2;
                std::vector<llama_token> path(m);
                for (auto & t : path) if (!(input >> t) || t < 0) return 2;
                book[key].push_back(path);
            }
            if (!input.eof() || book.empty()) return 2;
        } else return 2;
    }
    auto integer = [](std::string_view s) {
        int i = 0;
        auto r = std::from_chars(s.data(), s.data() + s.size(), i);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size() ? i : 0;
    };
    const int count = integer(argv[3]), block = integer(argv[4]);
    if (count < 1 || block < 2 || block > 32) return 2;
    llama_backend_init();
    try {
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        if (const char * offload = std::getenv("LLAMA_TEST_GPU_LAYERS")) {
            params.n_gpu_layers = integer(offload);
            if (params.n_gpu_layers < 1) throw std::runtime_error("invalid GPU layer count");
        }
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) throw std::runtime_error("model load failed");
        const auto * vocab = llama_model_get_vocab(model.get());
        if (embedded) {
            if (!book.empty() || !taala.empty()) throw std::runtime_error("embedded and external policies cannot be mixed");
            std::vector<char> data(16385);
            const int size = llama_model_meta_val_str(model.get(), "experimental.draft_policy", data.data(), data.size());
            if (size <= 0 || size > 16384) throw std::runtime_error("missing or oversized embedded policy");
            std::istringstream input(std::string(data.data(), size));
            int version, nc, nr;
            if (!(input >> version >> policy_min >> nc) || version != 1 ||
                (policy_min != 0 && (policy_min < 2 || policy_min > 4)) || nc < 1 || nc > 32)
                throw std::runtime_error("invalid policy header");
            taala.resize(nc);
            for (int & cap : taala) if (!(input >> cap) || cap < 0 || cap > 31)
                throw std::runtime_error("invalid embedded cap");
            if (!(input >> nr) || nr < 0 || nr > 256) throw std::runtime_error("invalid phrase count");
            for (int i = 0; i < nr; ++i) {
                int n, m;
                if (!(input >> n) || n < 2 || n > 4) throw std::runtime_error("invalid phrase key");
                std::vector<llama_token> key(n);
                for (auto & t : key) if (!(input >> t) || t < 0 || t >= llama_vocab_n_tokens(vocab))
                    throw std::runtime_error("invalid phrase token");
                if (!(input >> m) || m < 1 || m > 31) throw std::runtime_error("invalid phrase length");
                std::vector<llama_token> path(m);
                for (auto & t : path) if (!(input >> t) || t < 0 || t >= llama_vocab_n_tokens(vocab))
                    throw std::runtime_error("invalid phrase token");
                book[key].push_back(path);
            }
            std::string extra;
            if (input >> extra) throw std::runtime_error("extra policy data");
            trie = true;
        }

        const std::string_view prompt(argv[2]);
        for (const auto & [key, paths] : book) {
            for (const auto & path : paths) for (auto token : path) {
                if (token >= llama_vocab_n_tokens(vocab)) throw std::runtime_error("phrase book token outside model vocabulary");
            }
        }
        const bool special = std::getenv("TRIE_PARSE_SPECIAL") != nullptr;
        int n = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, true, special);
        if (n >= 0 || -int64_t(n) + count > llama_model_n_ctx_train(model.get())) throw std::runtime_error("bad prompt/context size");
        std::vector<llama_token> ids(-n);
        if (llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), true, special) != -n) throw std::runtime_error("tokenization failed");
        const char * repeat_arg = std::getenv("TRIE_REPEATS");
        const int repeats = repeat_arg ? integer(repeat_arg) : 3;
        if (repeats < 1 || repeats > 20) return 2;
        for (int i = 0; i < repeats; ++i) {
            Result base, spec;
            if (i % 2 == 0) { base = generate(model.get(), ids, count, 1, block, serial, trie, book); spec = generate(model.get(), ids, count, block, block, serial, trie, book, audit, taala, checkpoint, policy_min, latent_threshold); }
            else { spec = generate(model.get(), ids, count, block, block, serial, trie, book, audit, taala, checkpoint, policy_min, latent_threshold); base = generate(model.get(), ids, count, 1, block, serial, trie, book); }
            bool parity = base.tokens == spec.tokens && base.eos == spec.eos;
            std::cout << "{\"parity\":" << (parity ? "true" : "false") << ",\"eos\":" << (base.eos ? "true" : "false")
                      << ",\"tokens\":" << base.tokens.size() << ",\"base_ms\":" << base.ms << ",\"spec_ms\":" << spec.ms
                      << ",\"base_prefill_ms\":" << base.prefill_ms << ",\"spec_prefill_ms\":" << spec.prefill_ms
                      << ",\"spec_eos\":" << (spec.eos ? "true" : "false")
                      << ",\"base_calls\":" << base.calls << ",\"spec_calls\":" << spec.calls
                      << ",\"proposed\":" << spec.proposed << ",\"accepted\":" << spec.accepted
                      << ",\"rollbacks\":" << spec.rollbacks << ",\"replay_calls\":" << spec.replay_calls
                      << ",\"checkpoint_bytes\":" << spec.checkpoint_bytes << ",\"save_ms\":" << spec.save_ms
                      << ",\"verify_ms\":" << spec.verify_ms << ",\"replay_ms\":" << spec.replay_ms << ",\"latent_checked\":" << spec.latent_checked
                      << ",\"latent_skipped\":" << spec.latent_skipped;
            if (std::getenv("TRIE_LOG_IDS")) {
                auto emit = [](const char * field, const auto & ids) {
                    std::cout << ",\"" << field << "\":[";
                    for (size_t j = 0; j < ids.size(); ++j) std::cout << (j ? "," : "") << ids[j];
                    std::cout << ']';
                };
                emit("base_ids", base.tokens);
                emit("spec_ids", spec.tokens);
            }
            std::cout << "}\n";
            if (!parity) {
                auto mismatch = std::mismatch(base.tokens.begin(), base.tokens.end(), spec.tokens.begin(), spec.tokens.end());
                std::cerr << "First divergence at generated token index " << mismatch.first - base.tokens.begin() << '\n';
                if (audit && !serial && mismatch.first != base.tokens.end() && mismatch.second != spec.tokens.end()) {
                    const int end = ids.size() + (mismatch.first - base.tokens.begin());
                    std::vector<llama_token> prefix = ids;
                    prefix.insert(prefix.end(), base.tokens.begin(), mismatch.first);
                    // The producing block is the first one that continued through this
                    // position with the exact common prefix (including its input token).
                    for (const auto & step : spec.blocks) {
                        if (step.pos >= end || step.pos + static_cast<int>(step.input.size()) < end) continue;
                        if (!std::equal(step.input.begin(), step.input.begin() + end - step.pos, prefix.begin() + step.pos)) continue;
                        auto single = clean_probe(model.get(), ids, prefix, step, end - 1, false, block, count);
                        auto batch_token = clean_probe(model.get(), ids, prefix, step, end - 1, true, block, count);
                        std::cerr << "Audit no-rollback replay: clean_serial=" << single << " clean_batch=" << batch_token
                                  << " live_serial=" << *mismatch.first << " live_batch=" << *mismatch.second
                                  << " audited_batch_size=" << step.input.size() << '\n';
                        break;
                    }
                }
                throw std::runtime_error("greedy output or stopping mismatch");
            }
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
}
