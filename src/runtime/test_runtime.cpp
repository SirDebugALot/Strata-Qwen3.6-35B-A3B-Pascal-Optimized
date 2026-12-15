#include "strata/runtime/engine.hpp"
#include "strata/runtime/expert_policy.hpp"
#include "strata/runtime/draft_controller.hpp"
#include "strata/runtime/prompt_plan.hpp"
#include "strata/runtime/speculative_window.hpp"
#include "strata/runtime/speculative_round.hpp"
#include "strata/runtime/memory_budget.hpp"
#include "strata/runtime/qwen4_cache_plan.hpp"
#include "strata/runtime/qwen4_pcie.hpp"
#include "strata/runtime/qwen4_expert_profile.hpp"
#include <sstream>
#include "strata/runtime/draft_chain.hpp"
#include <iostream>
#include <stdexcept>
#include <limits>

using namespace strata::runtime;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static int loaded = 0, fed = 0;
static int feed_limit = 4;
static bool use_chat_markers = false;
static std::vector<int> feed_counts;
static bool frozen = false, bad_probe_rows = false;
static std::vector<std::pair<int,int>> probe_windows;
static int contexts_created = 0, contexts_destroyed = 0, contexts_live = 0;
static bool teardown_order_ok = true, fail_model_load = false;
namespace strata::runtime {
class HostContext final : public RuntimeContext {
public:
    bool alive = true;
    HostContext() { ++contexts_created; ++contexts_live; }
    ~HostContext() override { alive = false; ++contexts_destroyed; --contexts_live; }
};
std::unique_ptr<RuntimeContext> make_runtime_context() { return std::make_unique<HostContext>(); }
class Fake final : public ModelExecutor {
    int token_ = 0;
    bool tail_, decode_ = false;
    int expected_before_decode_ = 0;
    HostContext& runtime_;
public:
    explicit Fake(bool tail, RuntimeContext& runtime) : tail_(tail), runtime_(dynamic_cast<HostContext&>(runtime)) {}
    ~Fake() override { teardown_order_ok = teardown_order_ok && runtime_.alive; }
    int vocabulary() const override { return 64; }
    int prompt_tile() const override { return feed_limit; }
    int prompt_tail() const override { return tail_ ? 1 : 0; }
    void reset() override { token_ = fed = 0; decode_ = false; feed_counts.clear(); }
    int reuse_prefix(const std::vector<int32_t>&) override { reset(); return 0; }
    void begin_prompt(int unread) override { expected_before_decode_ = unread; }
    void feed(const int32_t*, int n, bool final) override {
        if (tail_ && final) check(decode_ && n == 1, "tail must run after decode resources are restored");
        else check(!decode_, "prompt batch must run before decode resources are restored");
        fed += n;
        feed_counts.push_back(n);
    }
    void begin_decode(const Sampling&) override {
        check(!decode_ && fed == expected_before_decode_, "one phase switch after exact prompt prefix");
        decode_ = true;
    }
    int32_t sample(const Sampling&, std::mt19937_64&) override { return ++token_; }
    std::vector<int32_t> step(int32_t, const Sampling&, std::mt19937_64&,
                            const std::vector<int32_t>&, int) override { return {++token_}; }
    Counters counters() const override { return {}; }
    int cached_experts() const override { return 3; }
    void save_profile() override {}
    void freeze_residency() override { frozen = true; }
    std::vector<float> teacher_forced_logits(std::span<const int32_t> tokens, bool batched, int keep) override {
        check(frozen && decode_, "probe must freeze residency and complete the actual prompt phases");
        check(keep >= 1 && keep <= (int)tokens.size(), "probe keeps a valid input prefix");
        probe_windows.push_back({(int)tokens.size(), keep});
        std::vector<float> result(tokens.size() * (size_t)vocabulary(), batched ? 2.f : 1.f);
        if (bad_probe_rows) result.pop_back();
        return result;
    }
};
std::string model_architecture(const std::string& path) { return path; }
std::array<int32_t, 3> model_prompt_markers(const std::string&, int32_t*, std::array<int32_t,2>*) {
    if (use_chat_markers) return {{50, 51, 52}};
    return {{-1, -1, -1}};
}
// Keep this host-only scheduler test independent of GGUF and CUDA. The
// dedicated test_model_metadata target exercises the real Qwen4 vocabulary.
ModelMetadata inspect_model_metadata(const std::string&, bool) {
    throw std::logic_error("unexpected GGUF inspection in host-only scheduler test");
}
std::unique_ptr<ModelExecutor> make_qwen4(const Options&, RuntimeContext&) {
    throw std::logic_error("unexpected Qwen4 GPU construction in host-only scheduler test");
}
std::unique_ptr<ModelExecutor> make_qwen(const Options&, RuntimeContext& runtime) {
    if (fail_model_load) throw std::runtime_error("simulated tensor import failure");
    loaded = 1; return std::make_unique<Fake>(false, runtime);
}
std::unique_ptr<ModelExecutor> make_gemma(const Options&, RuntimeContext& runtime) {
    loaded = 2; return std::make_unique<Fake>(true, runtime);
}
}
static void test_qwen4_cache_plan() {
    {
        Qwen4ExpertProfile example;
        for(int t=0;t<3;++t) for(int l=0;l<40;++l)
            example.record(l,{1,2,3,4,5,6,7,8+t});
        example.validate();
        std::array<size_t,40> stride{};
        stride[1]=200; stride[12]=100;
        const auto order=example.ranked(stride);
        check(order.size()==14 && order.front()==12*256+1 && order.back()==256+7,
              "expert rank respects bytes, supported layers and repeat use");
        const uint32_t header[]={Qwen4ExpertProfile::magic,1,40,256,3};
        std::string raw(reinterpret_cast<const char*>(header),sizeof(header));
        raw.append(reinterpret_cast<const char*>(example.counts.data()),sizeof(example.counts));
        std::istringstream valid(raw);
        Qwen4ExpertProfile decoded;
        decoded.read(valid);
        check(decoded.rows==3 && decoded.counts==example.counts,"Q4EP round trip");
        for(auto blob:{raw.substr(0,20),raw+"!",std::string("STRP")+raw.substr(4)}) {
            std::istringstream bad(blob);
            bool rejected=false;
            try { decoded.read(bad); } catch(const std::runtime_error&) { rejected=true; }
            check(rejected,"reject wrong or incomplete Qwen4 profile");
        }
    }
    using Budget=Qwen4PcieBudget;
    check(Budget::parse("400")==400 && Budget::parse("-1")==0 && Budget::parse("12x")==0 &&
          !Budget{}.paced() && !Budget{1600}.paced() && Budget{400}.paced(),"PCIe mode selection");
    Budget link{400};
    link.refill(50.,512);
    check(link.credit==6000000,"long decode credit");
    link.refill(100000.,512);
    check(link.credit==9600000,"bound idle-time credit");
    link.refill(50.,8);
    check(!link.credit,"skip late cold uploads");
    link.refill(50.,32);
    check(link.credit==2000000 && Budget::carry_per_layer(63*Budget::mib,1)==0 &&
          Budget::carry_per_layer(512*Budget::mib,56*Budget::mib)==8,"short decode and prefill headroom");
    const auto partial=Qwen4PromptLoan::fit(397,384,192,108);
    const auto combined=Qwen4PromptLoan::fit(397,448,224,126);
    check(partial.parts==384 && partial.bytes()==384 && combined.parts==0 &&
          combined.gate==224 && combined.packed==126 && combined.bytes()==350 &&
          Qwen4PromptLoan::fit(64,448,224,126).bytes()==0 &&
          Qwen4PromptLoan::fit(384,256,128,72).bytes()==384,
          "partial LM head loans must respect whole-buffer boundaries");
    check(qwen4_reserve_mib(Qwen4Display::Active,false,64)==96 &&
          qwen4_reserve_mib(Qwen4Display::Unknown,false,64)==96 &&
          qwen4_reserve_mib(Qwen4Display::Inactive,false,64)==16, "display-aware VRAM reserve");
    check(qwen4_reserve_mib(Qwen4Display::Active,true,parse_reserve_mib("16"))==16 &&
          qwen4_reserve_mib(Qwen4Display::Inactive,true,64)==64 &&
          qwen4_reserve_mib(Qwen4Display::Unknown,true,0)==0, "manual reserve must be exact");
    for(auto bad : {"-1","16mb","","2147483648"}) {
        bool rejected=false;
        try { (void)parse_reserve_mib(bad); } catch(const std::invalid_argument&) { rejected=true; }
        check(rejected, "invalid VRAM reserve accepted");
    }
    check(parse_cache_mib("-1")==-1 && parse_cache_mib("0")==0 &&
          parse_cache_mib("1152")==1152, "cache size flags");
    for (auto bad : {"-2","1x","","4294967296"}) {
        bool rejected=false;
        try { (void)parse_cache_mib(bad); } catch(const std::invalid_argument&) { rejected=true; }
        check(rejected, "invalid cache size accepted");
    }
    check(qwen4_net_reserve(16,4096,3403)==0 && qwen4_net_reserve(96,4096,3403)==0 &&
          qwen4_net_reserve(96,4096,4064)==64 && qwen4_net_reserve(96,4096,0)==96 &&
          qwen4_net_reserve(96,4096,4097)==96, "WDDM headroom credit");
    check(qwen4_physical_room(6*memory_mib,true)==0 &&
          qwen4_physical_room(128*memory_mib,true)==120*memory_mib &&
          qwen4_physical_room(128*memory_mib,false)==32*memory_mib, "max VRAM guard");
    check(qwen4_local_growth(100,116,32,32,16) && !qwen4_local_growth(100,100,32,48,16) &&
          !qwen4_local_growth(100,116,32,33,16) && !qwen4_local_growth(100,98,10,9,16),
          "max VRAM rejects migration and shared-only allocations");
    Qwen4CachePlan plan;
    const auto estimate=[](int rows){return size_t(100+rows);};
    check(plan.prompt_room(64*memory_mib,16*memory_mib)==0 &&
          plan.prompt_room(467*memory_mib,16*memory_mib)==371*memory_mib &&
          plan.prompt_room(467*memory_mib,128*memory_mib,8*memory_mib)==283*memory_mib &&
          plan.prompt_room(1381*memory_mib,880*memory_mib)==453*memory_mib &&
          plan.prompt_room(100*memory_mib,16*memory_mib,8*memory_mib)==0,
          "Qwen4 prompt planning reserves CUDA headroom and outstanding HC scratch");
    check(plan.fit_rows(2048,8,2148,estimate)==2048 &&
          plan.fit_rows(2048,8,1320,estimate)==1152 &&
          plan.fit_rows(2048,8,164,estimate)==64 &&
          plan.fit_rows(2048,8,0,estimate)==8 &&
          plan.fit_rows(39,8,150,estimate)==39,"Qwen4 prompt workspace fits available VRAM");
    constexpr size_t M=memory_mib;
    check(plan.ceiling(-1)==0, "no GPU-eligible layers");
    const auto linear=[](int rows) { return size_t(rows); };
    check(plan.fit_passes(15830,15830,7168,8000,linear)==7936 &&
          plan.fit_passes(15830,15830,7168,7935,linear)==7168 &&
          plan.fit_passes(14000,14000,7168,8000,linear)==7168 &&
          plan.fit_passes(32256,16384,7168,8064,linear)==8064 &&
          plan.fit_passes(15830,7168,7168,9000,linear)==7168 &&
          plan.fit_passes(15830,15830,7168,8000,[](int n){return size_t(n==7936?9999:1);})==8064,
          "Qwen4 sub-K tile search saves whole passes within the VRAM budget");
    // Estimate a large window with a discontinuity at the 384 MiB loan.
    const auto large=[](int n) {
        return (180*memory_mib)+size_t(n)*192*1024-(n<=4096?size_t(n)*96*1024:0);
    };
    check(plan.fit_rows(16384,8,600*M,large)==4096 &&
          plan.fit_rows(16384,8,1800*M,large)==8192 &&
          plan.fit_rows(16384,8,2600*M,large)==12288 &&
          plan.fit_rows(16384,8,4000*M,large)==16384 &&
          plan.fit_rows(6500,8,4000*M,large)==6500,"Qwen4 wider tiles use only surplus VRAM");
    // The next prompt can grow again after another process frees VRAM.
    const auto compact=[](int n){return (200*memory_mib)+size_t(n)*96*1024;};
    check(plan.fit_rows(4096,8,392*M,compact)==2048 &&
          plan.fit_rows(4096,8,488*M,compact)==3072 &&
          plan.fit_rows(4096,8,584*M,compact)==4096 &&
          plan.fit_rows(1024,8,4096*M,compact)==1024,
          "automatic prompt tile size and explicit upper bound");
    // Replay the 4 GB IQ3_S free-memory readings with representative phase
    // costs. A larger device can select MTP even at 128K. The same device
    // under load must make a different choice without any SKU-specific rule.
    const auto fit32=plan.mtp_fit(289*M,5*M,554*M,180*M,16*M,463*M);
    const auto fit64=plan.mtp_fit(619*M,5*M,554*M,180*M,16*M,463*M);
    const auto fit128=plan.mtp_fit(1279*M,5*M,554*M,180*M,16*M,463*M);
    check(fit32.fits(1203*M) && !fit64.fits(1105*M) && fit64.fits(2100*M) &&
          !fit128.fits(1750*M) && fit128.fits(2400*M),"MTP auto tracks free VRAM and context");
    check(fit32.fits(948*M) && !fit32.fits(948*M-1) &&
          !plan.mtp_fit(289*M,5*M,554*M,180*M,512*M,463*M).fits(1203*M) &&
          plan.mtp_fit(0,0,200*M,180*M,0,0).fits(296*M) &&
          !plan.mtp_fit(1,100,1,0,0,0).fits(96*M+100),
          "MTP auto uses peak phase, explicit reserve, existing KV and old pool");
    // Synthetic UD-IQ3_S 128K budgets. Hold non-KV allocations constant to
    // exercise headless and display GPUs without relying on a product name.
    for(size_t gib: {4,6,8,12,24}) {
        size_t room=plan.prompt_room((gib*1024-2880)*M,16*M);
        check(plan.gpu_kv_layers(room,10,132*M,4*M,554*M,562*M)==(gib==4?4:10),
              "Qwen4 INT8 KV spill follows free memory");
    }
    check(plan.gpu_kv_layers(1874*M,10,132*M,4*M,554*M,562*M)==10 &&
          plan.gpu_kv_layers(1873*M,10,132*M,4*M,554*M,562*M)==9 &&
          plan.gpu_kv_layers(400*M,10,132*M,4*M,554*M,562*M)==0 &&
          plan.gpu_kv_layers(128*M,4,33*M,30*M,0,0)==2 &&
          plan.gpu_kv_layers(4096*M,4,33*M,30*M,0,0)==4,
          "KV pool staging, growth peak and previously spilled layers");
    // Synthetic mixed strides with the same total as UD-IQ2_XXS. Simulate
    // 2880 MiB already allocated for the model, KV and other consumers.
    for (int l=0;l<40;++l) plan.add_layer(l,(l%2 ? 896 : 880)*1024);
    check(plan.count==10240 && plan.bytes==8880*M, "packed expert ceiling");
    check(plan.ceiling(0)==0 && plan.ceiling(1152)==1152*M &&
          plan.ceiling(24576)==plan.bytes, "manual cache limits");
    auto budget=[&](size_t gib, size_t workspace=0) {
        return plan.budget(plan.ceiling(-1),0,(gib*1024-2880)*M,96*M,workspace,true);
    };
    check(budget(3)==96*M && budget(4)==1120*M && budget(6)==3168*M &&
          budget(8)==5216*M && budget(12)==plan.bytes && budget(24,1024*M)==plan.bytes,
          "cache sizing across simulated VRAM capacities");
    const size_t prompt=budget(12,1024*M);
    check(prompt==8288*M && plan.budget(plan.bytes,plan.bytes,528*M,96*M,1024*M,true)==prompt,
          "prefill reclaims only the shortfall");
    check(plan.budget(plan.bytes,prompt,1024*M,96*M)==plan.bytes &&
          plan.budget(plan.bytes,0,8*M,96*M)==0 &&
          plan.budget(plan.bytes,M,0,96*M,0,true)==0, "regrowth and reserve underflow");
    std::array<size_t,40> used{};
    for (int l=0;l<40;++l) used[l]=plan.stride[l]*256;
    used[0]-=plan.stride[0]*3;
    check(plan.missing_slots(plan.stride[0],used)==3 &&
          plan.missing_slots(plan.stride[1],used)==0, "mixed-quant tail page");
    std::array<bool,10240> seen{};
    size_t n=0;
    check(plan.preload([&](int l,int e){
        auto& v=seen.at(l*256+e);
        check(!v, "duplicate preload entry");
        v=true; ++n;
        return true;
    }) && n==plan.count, "incomplete full preload");
    n=0;
    check(!plan.preload([&](int,int){return ++n<123;}) && n==123, "stop preload on allocation failure");
    Qwen4CachePlan mixed;
    mixed.add_layer(15,1024);
    check(mixed.preload([](int l,int){return l==15;}), "skip CPU-only layers");
}

int main() {
    try {
        test_qwen4_cache_plan();
        check(draft_window_limit(4, 9, 2) == 2 && draft_window_limit(4, 1, 9) == 1,
              "draft window must obey both output and context limits");
        bool no_room = false;
        try { draft_window_limit(4, 0, 9); } catch (const std::invalid_argument&) { no_room = true; }
        check(no_room, "exhausted context must not start a draft");
        std::array<int32_t, 4> draft_storage{};
        int proposed = 0, admitted = 0;
        auto next = [&](int32_t previous, int) { ++proposed; return previous + 1; };
        auto take = [&](int32_t, int) { ++admitted; return true; };
        auto chain = prepare_draft_chain(draft_storage, 4, 10, [](int){ return true; }, next, take);
        check(chain.size() == 4 && chain[3] == 13 && proposed == 3 && admitted == 3,
              "one known row and admitted guesses form the actual causal chain");
        proposed = admitted = 0;
        chain = prepare_draft_chain(draft_storage, 4, 10, [](int i){ return i < 1; }, next, take);
        check(chain.size() == 2 && proposed == 1 && admitted == 1,
              "a pre-proposal stop must not consume another draft or sampling draw");
        proposed = 0;
        chain = prepare_draft_chain(draft_storage, 4, 10, [](int){ return true; }, next,
                                    [](int32_t,int){ return false; });
        check(chain.size() == 1 && proposed == 1,
              "a rejected weak first draft must fall back to the known input only");
        no_room = false;
        try { prepare_draft_chain(draft_storage, 5, 10, [](int){ return true; }, next, take); }
        catch (const std::invalid_argument&) { no_room = true; }
        check(no_room && proposed == 1, "invalid storage capacity must fail before invoking a model hook");
        proposed = admitted = 0;
        int checks = 0;
        chain = prepare_draft_chain(draft_storage, 1, 10, [&](int){ ++checks; return true; }, next, take);
        check(chain.size() == 1 && proposed == 0 && admitted == 0 && checks == 0,
              "a one-row output/context budget must not even ask the draft gate");
        chain = prepare_draft_chain(draft_storage, 4, 10, [&](int i){ ++checks; check(i == 0, "first gate index"); return false; }, next, take);
        check(chain.size() == 1 && proposed == 0 && admitted == 0 && checks == 1,
              "stopping before the first draft must preserve model state and RNG draws");
        struct Resident { int layer, expert; size_t bytes; uint64_t score; };
        std::vector<Resident> residents{{0,0,12,100},{1,0,6,60},{0,1,4,60},{1,1,4,50}};
        rank_expert_cache(residents, [](const Resident& a, const Resident& b) {
            return a.score != b.score ? a.score > b.score : a.expert < b.expert;
        });
        const auto fitted = fit_expert_cache(residents, 10, [](const Resident& c){ return c.bytes; });
        check(fitted.bytes == 10 && fitted.experts.size() == 2 && fitted.experts[0].layer == 1 &&
              fitted.experts[1].layer == 0, "an oversized high-ranked expert must not exclude later whole experts that fit");
        std::vector<Resident> near_limit{{0,0,std::numeric_limits<size_t>::max()-2,9},{0,1,4,8},{0,2,2,7}};
        const auto full = fit_expert_cache(near_limit, std::numeric_limits<size_t>::max(), [](const Resident& c){ return c.bytes; });
        check(full.bytes == std::numeric_limits<size_t>::max() && full.experts.size() == 2 && full.experts.back().expert == 2,
              "ranked cache byte admission must not overflow near the host integer limit");
        bool empty_payload = false;
        try { fit_expert_cache(std::vector<Resident>{{0,0,0,1}}, 10, [](const Resident& c){ return c.bytes; }); }
        catch (const std::invalid_argument&) { empty_payload = true; }
        check(empty_payload, "an empty expert payload must fail explicitly rather than receive a fake slot");
        auto memory = expert_arena_budget(100, 110, 0, 100, 20);
        check(memory.baseline == 0 && memory.extra == 10 && memory.total == 10,
              "reported-free allowance must cover the reserve deficit before admitting cache bytes");
        memory = expert_arena_budget(100, 110, 0, 100, 20, ExtraBudgetMode::AfterReserve);
        check(memory.baseline == 0 && memory.extra == 20 && memory.total == 20,
              "decode increment must preserve its distinct post-reserve meaning");
        memory = expert_arena_budget(100, 10, 20, 75, 40);
        check(memory.baseline == 70 && memory.extra == 5 && memory.total == 75,
              "startup/runtime reserves and fixed cache ceiling must all be respected");
        check(memory_reserve_deficit(10, 40, 5) == 25 && memory_reserve_deficit(10, 10, 5) == 0,
              "module warmup reserve trimming must not subtract unsigned free memory");
        auto loan = prompt_memory_loan(20*memory_mib+1, 5*memory_mib, 2*memory_mib, 64);
        check(loan.workspace == 15*memory_mib+1 && loan.cache == 2*memory_mib && loan.reserve_mib == 98,
              "prompt restore needs net workspace plus cache rounded up and allocator slack");
        check(prompt_memory_loan(1, 2, 0, 0, 0).reserve_mib == 0,
              "a larger decode arena is not a negative prompt loan");
        bool overflow = false;
        try { expert_arena_budget(std::numeric_limits<size_t>::max(), 0, 0, 1, 1); }
        catch (const std::overflow_error&) { overflow = true; }
        check(overflow, "free plus allowance overflow must fail without admitting corrupt cache sizes");
        overflow = false;
        try { prompt_memory_loan(std::numeric_limits<size_t>::max(), 0, 1, 0); }
        catch (const std::overflow_error&) { overflow = true; }
        check(overflow, "workspace plus cache overflow must fail before a phase resize");
        overflow = false;
        try { prompt_memory_loan(memory_mib, 0, 0, std::numeric_limits<int>::max()); }
        catch (const std::overflow_error&) { overflow = true; }
        check(overflow, "MiB reserve must fit the native allocation interface");
        ExecutionProfile initial, final;
        initial.cuda = {true, 10,20,30,40,50,60,70,80, 90,100,110,120,130,140,150,160};
        final.cuda = {true, 11,22,33,44,55,66,77,88, 99,110,121,132,143,154,165,176};
        const auto gpu = final.delta(initial).cuda;
        check(gpu.enabled && gpu.head_ms == 1 && gpu.shared_ms == 2 && gpu.experts_ms == 3 &&
              gpu.tail_ms == 4 && gpu.merge_copy_ms == 5 && gpu.logits_ms == 6 && gpu.draft_ms == 7 &&
              gpu.whole_cpu_gap_ms == 8 && gpu.spans == 9 && gpu.dropped == 10 && gpu.capture_spans == 11 &&
              gpu.whole_cpu_gap_samples == 12 && gpu.graph_replays == 13 && gpu.graph_records == 14 &&
              gpu.verify_whole == 15 && gpu.verify_halves == 16, "decode CUDA deltas must exclude prefill counters");
        Options unsupported; unsupported.model = "qwen35moe"; unsupported.cuda_stage_profile = true;
        bool unsupported_profile = false;
        try { Engine probe(unsupported); } catch (const std::invalid_argument&) { unsupported_profile = true; }
        check(unsupported_profile, "unannotated model must not report fabricated GPU timings");
        const std::vector<int32_t> inputs{0,1,2,5};
        std::vector<int32_t> emitted, accepted;
        auto rows = [](int i) { return VerifiedToken{i+1, i<2}; };
        auto observe = [&](int32_t t) { accepted.push_back(t); };
        auto w = resolve_verified_window(inputs, 8, {}, rows, observe);
        emit_committed_window(inputs, w, emitted);
        check(w.keep == 3 && w.accepted == 2 && emitted == std::vector<int32_t>({1,2,3}) &&
              accepted == std::vector<int32_t>({1,2}), "rejected suffix must leave only accepted state and one target token");
        accepted.clear();
        const std::vector<int32_t> eos{1};
        w = resolve_verified_window(inputs, 8, eos, rows, observe);
        emit_committed_window(inputs, w, emitted);
        check(w.keep == 1 && emitted == eos && accepted.empty(), "matching EOS proposal must remain unfed");
        accepted.clear();
        w = resolve_verified_window(inputs, 2, {}, rows, observe);
        emit_committed_window(inputs, w, emitted);
        check(w.keep == 2 && emitted == std::vector<int32_t>({1,2}) && accepted == std::vector<int32_t>({1}),
              "length cutoff must not commit the final emitted matching proposal");
        accepted.clear();
        w = resolve_verified_window(inputs, 8, {},
            [](int i) { return VerifiedToken{i==0?1:17, i==0}; }, observe);
        emit_committed_window(inputs, w, emitted);
        check(w.keep == 2 && emitted == std::vector<int32_t>({1,17}), "p/q rejection callback emits residual token once");
        std::vector<int> order;
        auto prep = [&]() -> std::span<const int32_t> { order.push_back(1); return inputs; };
        auto scalar = [&](auto& output) { order.push_back(2); output.push_back(42); };
        auto verify = [&](auto) { order.push_back(3); };
        auto commit = [&](auto, const WindowCommit& plan) {
            order.push_back(4); check(plan.keep == 3 && emitted.empty(), "state must commit before output materialization");
        };
        auto finish = [&](auto, const WindowCommit&) { order.push_back(5); };
        auto abort = [&] { order.push_back(6); };
        run_speculative_round(8, {}, emitted, prep, scalar, verify, rows, [](int32_t){}, commit, finish, abort);
        check(order == std::vector<int>({1,3,4,5}) && emitted == std::vector<int32_t>({1,2,3}), "shared native round order");
        order.clear();
        run_speculative_round(1, {}, emitted, [&]() { return std::span<const int32_t>(inputs.data(),1); },
                              scalar, verify, rows, [](int32_t){}, commit, finish, abort);
        check(order == std::vector<int>({2}) && emitted == std::vector<int32_t>({42}), "scalar fallback must not verify or commit a window");
        order.clear(); bool aborted = false;
        try {
            run_speculative_round(8, {}, emitted, prep, scalar, [&](auto) { throw std::runtime_error("verify failure"); },
                                  rows, [](int32_t){}, commit, finish, [&] { aborted=true; throw std::runtime_error("reset failure"); });
        } catch (const std::runtime_error& e) { check(std::string(e.what()) == "verify failure", "abort must preserve the original diagnostic"); }
        check(aborted && emitted.empty(), "failed round must reset reusable state and emit nothing");
        const std::vector<int32_t> chat{100,20,101,102,100,21,101,102,100,22};
        check(prompt_boundaries(chat, {{100,101,102}}) == std::vector<int>({4,8}), "turn boundaries and newline");
        check(prompt_boundaries(chat, {{-1,-1,-1}}).empty(), "models without turn markers keep ordinary tiles");
        check(prompt_boundaries({100,10,101,102,100,11,12}, {{100,101,102}}, 11) == std::vector<int>({4}),
              "assistant-only planning retains the final assistant checkpoint");
        check(prompt_boundaries({100,10,101,102,100,10,12}, {{100,101,102}}, 11).empty(),
              "assistant-only planning batches a prompt ending in a user turn");
        ExpertPolicy policy;
        std::vector<ExpertCandidate> candidates{
            {0, 0, 0, 0, 1, 0, true, false}, {0, 1, 0, -1, 5, 0, false, false},
            {1, 0, 1, 0, 2, 0, true, false}, {1, 1, 1, -1, 20, 0, false, true},
            {2, 0, 2, -1, 50, 0, false, false}};
        auto plan = policy.plan(candidates, 8);
        check(plan.size() == 1 && plan[0].incoming.layer == 0 && plan[0].outgoing.expert == 0,
              "planner must reject pending experts and incompatible empty groups");
        candidates[3].pending = false;
        plan = policy.plan(candidates, 1);
        check(plan.size() == 1 && plan[0].incoming.layer == 1, "budget must select the greatest valid gain");
        check(!policy.admits(3, 2) && policy.admits(3.1, 2), "strict hysteresis boundary");
        check(!policy.admits(std::numeric_limits<double>::quiet_NaN(), 0), "NaN score must never be admitted");
        policy.victim_multiplier = 2; policy.margin = 2; policy.minimum = 2; policy.strict_margin = false;
        check(policy.admits(6, 2) && !policy.admits(5.9, 2), "multiplicative admission boundary");
        DraftPolicy speculative(4);
        DraftController drafts;
        check(drafts.begin(true, speculative), "draft startup must permit an initial probe");
        check(drafts.wants(0), "initial unknown draft cost must permit measurement");
        check(!drafts.takes(0, 0.001, 8), "a very unlikely expensive draft must not force a four-token window");
        check(speculative.choose(1, 0, 0).t == 1, "no usable proposal means scalar verification");
        speculative.observe(false, 1, 0, 0, drafts.end(1, 1, 12, false));
        check(!drafts.begin(false, speculative), "a model without a draft block must not be drafted");
        for (const auto& name : {"qwen35moe", "gemma4"}) {
            Options o; o.model = name; o.context = 32;
            Engine engine(o);
            check(contexts_live == 1, "the core must create exactly one live context for its model executor");
            check(loaded == (o.model == "gemma4" ? 2 : 1), "GGUF architecture dispatch");
            std::vector<int32_t> out;
            std::atomic<bool> cancel{false};
            int progress = 0;
            auto r = engine.generate({10,11,12,13,14,15}, 8, {}, {3}, cancel,
                [&](int32_t t) { out.push_back(t); },
                [&](int at, int total, double) { progress = at; check(total == 6, "progress total"); });
            check(r.generated == 3 && r.finish == "stop" && out.back() == 3, "EOS must include one final emitted token");
            check(fed == 6 && progress == 6, "all prompt tiles must be processed exactly once");
            out.clear();
            r = engine.generate({10,11}, 2, {}, {}, cancel, [&](int32_t t) { out.push_back(t); });
            check(r.generated == 2 && out.size() == 2 && r.finish == "length", "output budget must be exact");
            bool rejected = false;
            try { engine.generate({64}, 1, {}, {}, cancel, [](int32_t){}); }
            catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, "invalid token must be rejected before model execution");
            out.clear();
            r = engine.generate({10}, 1, {}, {}, cancel, [&](int32_t t) { out.push_back(t); });
            check(fed == 1 && r.generated == 1, "one-token prompt must not lose its decode-phase tail");
            frozen = false;
            auto logits = engine.logit_probe({10,11,12}, {13,14}, true);
            check(fed == 3 && frozen && logits.size() == 128 && logits[0] == 2.f,
                  "teacher forcing must preserve prompt phases and return every full-vocabulary row");
            frozen = false;
            rejected = false;
            try { engine.logit_probe({10}, {64}, false); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected && !frozen, "invalid probe tokens must be rejected before mutating model state");
            rejected = false;
            try { engine.logit_probe({10}, std::vector<int32_t>(32, 1), true); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected && !frozen, "probe continuation must fit the configured context");
            probe_windows.clear();
            logits = engine.logit_probe({10}, std::vector<int32_t>(9, 11), true);
            check(logits.size() == 9*64 && probe_windows == std::vector<std::pair<int,int>>({{4,4},{4,4},{1,1}}),
                  "common probe scheduling must handle several windows and an exact scalar tail");
            probe_windows.clear();
            logits = engine.logit_probe({10}, std::vector<int32_t>(9, 11), true, true);
            check(logits.size() == 9*64 && probe_windows.size() == 9 && probe_windows.front() == std::pair<int,int>(4,1) &&
                  probe_windows[6] == std::pair<int,int>(3,1) && probe_windows.back() == std::pair<int,int>(1,1),
                  "rollback probes must restore speculative suffix state after every committed known row");
            frozen = false;
            rejected = false;
            try { engine.logit_probe({10}, {11}, false, true); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected && !frozen, "rollback cannot be silently performed as a scalar probe");
            bad_probe_rows = true;
            rejected = false;
            try { engine.logit_probe({10}, {11}, false); } catch (const std::logic_error&) { rejected = true; }
            bad_probe_rows = false;
            check(rejected, "malformed logit rows must fail rather than write a truncated diagnostic");
        }
        check(contexts_created == 2 && contexts_destroyed == 2 && contexts_live == 0 && teardown_order_ok,
              "common core must destroy tensor/graph callbacks before releasing its sole context owner");
        {
            Options o; o.model = "qwen35moe"; o.context = 10000;
            feed_limit = o.context;
            Engine engine(o);
            const std::atomic<bool> cancel{false};
            engine.generate(std::vector<int32_t>(8192, 11), 1, {}, {}, cancel, [](int32_t){});
            check(feed_counts == std::vector<int>({8192}) && fed == 8192,
                  "a logical full-turn feed must not be capped by an unrelated physical workspace tile");
            feed_limit = 4;
        }
        {
            use_chat_markers = true;
            feed_limit = 8192;
            Options o; o.model = "qwen35moe";
            const std::atomic<bool> cancel{false};
            std::vector<int32_t> chat_turn(8192, 11);
            chat_turn[0] = chat_turn[8187] = 50;
            chat_turn[100] = 51; chat_turn[101] = 52;
            Engine standard(o);
            standard.generate(chat_turn, 1, {}, {}, cancel, [](int32_t){});
            check(feed_counts == std::vector<int>({102,8085,5}), "default checkpoint boundaries changed");
            o.qwen36_pascal = true;
            Engine optimized(o);
            optimized.generate(chat_turn, 1, {}, {}, cancel, [](int32_t){});
            check(feed_counts == std::vector<int>({8192}), "zero-slot Qwen3.6 must keep the whole turn together");
            use_chat_markers = false;
            feed_limit = 4;
        }
        const int prior_contexts = contexts_created;
        for (const auto* arch : {"qwen4exp", "gemma4"}) {
            Options wrong; wrong.model = arch; wrong.qwen36_pascal = true;
            bool rejected = false;
            try { Engine invalid(wrong); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected && contexts_created == prior_contexts, "Qwen3.6 flags must fail before GPU allocation");
        }
        bool rejected_load = false;
        Options bad; bad.model = "unsupported";
        try { Engine invalid(bad); } catch (const std::invalid_argument&) { rejected_load = true; }
        check(rejected_load && contexts_created == prior_contexts,
              "unsupported metadata must be rejected before creating any runtime context");
        bad.model = "qwen35moe";
        fail_model_load = true; rejected_load = false;
        try { Engine invalid(bad); } catch (const std::runtime_error&) { rejected_load = true; }
        fail_model_load = false;
        check(rejected_load && contexts_created == prior_contexts+1 && contexts_destroyed == contexts_created && contexts_live == 0,
              "failed tensor loading must release the core context without a leaked model owner");
        std::cout << "PASS: common cache admission, slot-group safety, budgets, model dispatch, prompt tiles, EOS and output limits\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
