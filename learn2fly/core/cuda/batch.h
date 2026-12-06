// The batch the kernel steps: raw device pointers only, so kernel.cu never sees torch headers.
#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

constexpr int MAX_B = 512;  // runs per batch; the per-run constants live in shared memory
constexpr int KMAX = 32;    // the rule's records per block at most
constexpr int RULE_CONSTS = 13, CAUSAL_CONSTS = 28;
// A lane's mask word, carried in the state: a block's e, i and forced steps at fixed offsets
// (KBITS steps a block at most), the two pending routes, the awake bit the lane's last
// integration left for the block that integrates next, and the static bits gpu.prepare sets
// per context: a role that keeps the lane active always or whenever its run's graded drive is
// nonzero, and the lane's kind.
constexpr int KBITS = 18;
constexpr int BIT_FORCED = 2 * KBITS;
constexpr unsigned long long M_PEND_S = 1ull << (3 * KBITS), M_PEND_B = 1ull << (3 * KBITS + 1);
constexpr unsigned long long M_INPUT = M_PEND_B | (M_PEND_B - 1);
constexpr unsigned long long M_AWAKE = 1ull << 56, M_ALWAYS = 1ull << 57;
constexpr unsigned long long M_GTARGET = 1ull << 58, M_FULL = 1ull << 59;
constexpr unsigned long long M_BOXED = 1ull << 60;  // the scan's own: the bitmap flagged the lane
constexpr unsigned long long M_RECORD = 1ull << 61;  // the lane's spikes go to the record
constexpr unsigned long long M_STATIC = M_ALWAYS | M_GTARGET | M_FULL | M_RECORD;
constexpr int SLOTS = 6;  // keys a lane's inbox line holds; a seventh spills to the dense entry

// Per-neuron rules, split by what varies: four constants per (cell, column) and a family row
// per (cell, column) of the decays, reversal and release terms, 8 to 11 distinct rows a graph
// (gpu.families); a run reads its column. lif.rules' 21 fields stay the host's table.
enum CellField { C_R, C_V_TH, C_V_REST, C_V_RESET, CELL_FIELDS };
enum FamField {
    F_AM, F_DT_TAU, F_AG, F_AGI, F_AGB, F_AGS, F_AD, F_AD2, F_E_I, F_RELEASE, F_RELEASE2,
    F_GRADED, F_PRESYN, F_ADAPT, F_GAIN, F_R_AX, F_GPCR, F_FAC, F_FAC_MAX, F_IH, F_NOISE,
    F_GRADED_V0, F_GPCR_K, F_DESENS, F_E_K, F_CA_INC, F_ACA, F_BK, F_CA_HALF, F_GA,
    F_P_REL, F_Q_SIGMA, F_E_COST, F_A_ATP, F_G_KATP, F_G_ADO, NFAM
};
// A lane's kind (M_FULL): PLAIN holds v, ge, gi and ref; FULL adds gs, gb, x, x2, the drive,
// the probe and the graded push.

// A lane's summed input. f32 sums its events exactly as int64 at 2^-40 nS, so a trajectory is
// the same whatever order the inbox receives them in: across launches, batch widths and
// processes. f64 keeps float sums as the CPU kernel's parity oracle, in the atomics' order.
template <typename T> struct Sum { using type = double; };
template <> struct Sum<float> { using type = int64_t; };
constexpr float FIX = 1099511627776.0f;  // 2^40 units per nS
// The inbox's sums: under f32 int32 at 2^21 units per nS (+-1,024 nS a lane, step and route; a sum
// past it censors the run), so a lane's line is the keys word and SLOTS sums in one 32 B sector;
// under f64 doubles in a 64 B line.
template <typename T> struct Inbox { using type = double; static constexpr int LINE = 8; };
template <> struct Inbox<float> { using type = int32_t; static constexpr int LINE = 4; };
constexpr float FIX_IN = 2097152.0f;

// A lane's state in two records, so an active lane reads and writes one aligned record where
// it touched five arrays: the membrane, the fast conductances, the refractory count and the
// context's refractory length (0 on a forced terminal); then a FULL lane's slow conductances and
// release resources. Index = neuron * B + run.
template <typename T>
struct alignas(4 * sizeof(T)) Hot {
    T v, ge, gi;
    short ref, frozen;
};
template <typename T>
struct alignas(4 * sizeof(T)) Slow {
    T gs, gb, x, x2;
};
template <typename T>
struct alignas(2 * sizeof(T)) Aux {
    T ca, atp;  // intracellular [Ca2+] and metabolic energy pool [0, 1]
};

template <typename T>
struct Consts {
    T e_e, inh;  // inh: the inhibitory multiplier, 1 if none
    T e_k, pre_half;            // lif.E_K, lif.PRE_HALF x gain
    float exc;                  // float32(gain * G_SYN), as lif.launch rounds it
    int ref_steps, accumulate, steps;
    int trial0;     // the run's trial start in steps: its own baseline (lif.baseline_ms)
    int table_col;  // this run's column of Batch::cell, fam_id and kind
    int seed;       // the run's seed, for deterministic intrinsic channel noise (F_NOISE)
};

// The rule's state over every replicate, [replicate][KC row][compartment] as plasticity.Rule
// holds it, with the KC trace per [replicate][row]. cuda/rule.cuh advances one pair of it, and
// plasticity.py's numba loop is the oracle those forms are held against.
struct Pairs {
    double *dop, *g, *ip3, *camp, *er, *alpha, *beta, *ts, *coin;
    double *prot, *tag, *latent;  // the causal rule's M2 state, null under the timing rule
    double *k, *tk;
    int N, C;
};

// A dose group's state per run: D, G and IP3 at its stamp and the running integrals of its
// read since its anchor, whose epoch counts the sweeps' re-anchors. A record holds the same at
// one event, and a pair's cache the epoch and integrals at its own stamp (phase.cuh). A block
// holds KMAX step records and the sweep's, at bit 32.
enum GroupState { GS_D, GS_G, GS_IP3, GS_TS, GS_ANCHOR, GS_EPOCH, GS_C, GS_CA, GS_CC, GS_FIELDS };
enum GroupEvent {
    EV_T, EV_ANCHOR, EV_EPOCH, EV_C, EV_CA, EV_CC, EV_D, EV_G, EV_IP3, EV_NEXT, EV_FIELDS
};
enum PairCache { PC_EPOCH, PC_C, PC_CA, PC_CC, PC_FIELDS };
constexpr int EV_SWEEP = 32;

// The rule advanced inside the launch (gpu-design.md, milestone 5). `fired` is one word per
// rule cell and run, the block's spike steps as bits, written by the lane and read by the rule
// phase behind a grid sync; the prologue zeroes it, and a sleeping lane's word stays zero. A KC
// row's doses and its plastic edges are CSRs over the rows, the doses in ascending DAN order,
// which is the order the CPU record delivers them in.
struct RuleIn {
    Pairs pairs;
    int on;  // 0 when the launch carries no rule, and every field below goes unread
    int R;   // rows of `fired`: the KC rows, then the DAN rows
    const int* live;  // [B] 1 where the rule writes the run; a frozen twin keeps its start
    unsigned* fired;
    unsigned* dan_any;        // [2][B] every DAN's steps OR-ed, by block parity: most blocks
                              // carry no dose at all and skip the scan of a row's dosing cells
    const int* rule_row;      // [n] the cell's row in `fired`, or -1
    const int64_t* dose_ptr;  // [N + 1]
    const int* dose_dan;      // [doses] the DAN's row in `fired`
    const int* dose_col;      // [doses] the compartment
    const double* dose_amt;   // [doses]
    const int64_t* edge_ptr;  // [N + 1] the KC row's plastic edges
    const int* edge_of;       // [entries] the edge's row in `share`, `w` and `eff`
    const double* share;      // [E][C]
    double* w;                // [B][E][C]
    int E;
    // [13] plasticity.Rule.consts, or flattened [C][28] causal.KEYS, then the fixed normalizer,
    // with its collocation table [3][5][5] and each pair's first labelled edge [N][C] or -1
    int causal;
    const double* consts;
    const double* collocation;
    const int* first;
    // An event's session time is t_ms + (step - trial_step) * dt_ms, one product and one sum
    // from an integer step as the host's record has it, so both paths stamp the same double.
    double t_ms;     // session time at the trial's first step
    int trial_step;  // that step, counted from the launch window's step 0; negative past it
    double dt_ms;
    double sweep_ms;  // plasticity.SWEEP_MS: a block crossing its grid advances every pair
    int camp_on, ip3_on;
    // Factored: the dosed pairs grouped by column and dose list, each group's state per run and
    // its block's records. group_of [N][C] is a pair's group or -1, gdose_* each group's doses in
    // a pair's order, group_col its column; gstate [B][G][GS_FIELDS], ev [B][G][KMAX + 1]
    // [EV_FIELDS], ev_mask [B][G] the block's record steps and dose_steps its dose steps;
    // member_steps [2][B][G] its member KC spikes by block parity; cache [B][N][C][PC_FIELDS].
    int factored, G;
    const int* group_of;
    const int64_t* gdose_ptr;
    const int* gdose_dan;
    const double* gdose_amt;
    const int* group_col;
    double* gstate;
    double* ev;
    unsigned long long* ev_mask;
    unsigned* dose_steps;
    unsigned* member_steps;
    double* cache;
    // A bulk pass closes a launch's events in one kernel pair rather than a phase per block, so
    // a group re-anchors at the sweep grid between events and a pair may close over several
    // epochs: ep_table [B][G][ep_stride][EP_FIELDS] holds each closed epoch's anchor and final
    // integrals from epoch0 [B][G], the group's epoch at the launch's start. Null on the
    // per-block path, where every pair meets each sweep and so never trails an epoch.
    double* ep_table;
    double* epoch0;
    int ep_stride;
};
enum Epoch { EP_ANCHOR, EP_C, EP_CA, EP_CC, EP_FIELDS };

// A launch's rule events for the bulk pass, from its spike record (gpu._replay): per (run,
// group) its events in step order with each event's doses in ascending DAN, the subset of
// those that dose, and per (run, KC row) its own spikes. rec holds one record per event.
struct Replay {
    const int64_t* gev_ptr;       // [B * G + 1]
    const int* gev_step;          // [events] the launch window's step
    const int64_t* gev_dose_ptr;  // [events + 1]
    const double* gev_dose_amt;
    const int64_t* gdose_ptr;     // [B * G + 1] into gdose_ev, absolute event indices
    const int* gdose_ev;
    const int64_t* own_ptr;       // [B * N + 1]
    const int* own_step;
    double* rec;                  // [events][EV_FIELDS]
};

template <typename T>
struct Batch {
    // graph: the pushed edges, a sender's with a nonzero fast or slow weight (lif.routed); a
    // modulatory sender's fast weight is zero here, since the state it fed has no reader
    const int64_t* ptr;
    const int* post;
    const float* weight;
    const float* weight_slow;
    int n;
    // runs
    int B;
    const Consts<T>* consts;
    int delay, K, R_ring, T_max;  // K = delay steps per block; R_ring = delay ring slots
    int step0;                    // kernel steps before this launch: the ring's and the blocks' phase
    const int* live;              // per step: 1 + the highest run index still running
    T v_graded;                   // lif.V_GRADED
    // per-neuron rules: cell [n][C][CELL_FIELDS] and fam_id [n][C] into fam [F][NFAM], read by
    // Consts::table_col
    const T* cell;
    const unsigned char* fam_id;
    const T* fam;
    int F, C;
    int force_awake;  // L2F_AWAKE: every lane integrates every block, the sleep's check
    Hot<T>* hot;
    Slow<T>* slow;  // gs the slow excitatory route's, gb the GABA-B route's; x, x2 in 0-1
    Aux<T>* aux;    // intracellular [Ca2+] and metabolic energy pool [0, 1] on FULL lanes
    // slow inputs waiting for their delay block's end, [2][n * B] by that block's parity
    typename Sum<T>::type* pending_b;
    typename Sum<T>::type* pending_s;
    unsigned long long* mask;  // [2][n * B] by the block's parity, the M_ bits above
    // the forced raster by delay block: force_ptr [blocks + 1] into the lanes and their forced
    // bits, so the block before ORs them in one pass
    const int* force_ptr;
    const int* force_lane;
    const int64_t* force_bit;
    // delay ring [B][R_ring][cap_ring]: the senders delivered at or after T_max with the two
    // factors each carries, the one carry between launches; the prologue expands it
    int* ring;
    T* ring_x;
    T* ring_x2;
    int* ring_n;
    int cap_ring;
    // The inbox, by the block's parity. front [2][n * B][Inbox<T>::LINE] is a lane's line: the
    // first word holds SLOTS six-bit keys, 2 k + s + 1 for step k of the block on route s (0 e,
    // 1 i) and 0 empty, claimed by CAS in arrival order, with a sum behind each, summed as
    // batch.h's Sum by atomic adds, so they are order-free and an event and its lane touch one
    // line. A key past SLOTS spills to the dense acc [2][n * B][2 * delay], entry 2 k + s,
    // flagged in the mask (bit k for e, KBITS + k for i); bitmap [2][bwords] holds a bit per
    // lane with any input, which the scan reads and clears. A lane that reads its line stores
    // zeros back, so the inbox is empty at every launch's end. The block's active lanes, PLAIN
    // then FULL, gather in alist [2][n * B] behind acount [2 parities][2 kinds], so every CTA
    // integrates an equal slice.
    unsigned long long* front;
    // bitmap [2][bwords]: a lane's bit is set by everything that can make it integrate next in
    // that parity (an inbox key, a pending slow sum, a forced step, its own awake verdict), so
    // the scan reads only flagged lanes' masks; sbits [bwords] the lanes active by role or as a
    // graded target, fixed per context
    unsigned long long* bitmap;
    const unsigned long long* sbits;
    int bwords;
    typename Inbox<T>::type* acc;
    int* alist;
    int* acount;  // then [4 + parity] the scan's next 32-word chunk
    // The block's hub spikes, a fan-out of HUB edges or more, queued grid-wide so every CTA shares
    // their edges instead of the CTA whose lane fired: hub [6] by the inbox parity holds the
    // queue's entries << 40 | pairs, the drain's cursor and the CTAs whose lanes are done; hubq
    // [hubcap] the entries (kernel.cu's Spike), hubp [hubcap] each entry's first pair
    unsigned long long* hub;
    void* hubq;
    long long* hubp;
    int hubcap;
    // probes: probe_col[neuron] is its row in v_out or -1; v_out [P][t_out][B], t_out the
    // longest trial in steps; g_out [P][4][t_out][B], ge, gi, gs and gb at the same write,
    // runs fastest so the lanes over one cell's runs write contiguous words
    const int* probe_col;
    T* v_out;
    T* g_out;
    int t_out;
    // output [B][cap_out]
    int* out_step;
    int* out_nrn;
    int* out_n;
    int cap_out;
    int* overflow;  // per run: bit 0 spike cap, bit 1 ring cap, bit 2 an inbox sum's range
    int* count;     // [n * B] spikes per lane from its run's trial start; null when not kept
    const int* drive_col;
    const T* drive_g;  // [driven cells][T_max][B], direct conductance at e_e in nS
    // graded senders, gathered by their targets instead of fanned out through the inbox:
    // grad_col[neuron] is its row in gdrive or -1, grad_ptr/grad_row each target's graded
    // in-edges by the sender's row with their two weights and plastic column inline, the fast
    // one zero from a modulatory sender, and gdrive [2][G][B] holds the drive a sender last
    // pushed, indexed by the delay block's parity so no block reads its own write
    const int* grad_col;
    const int* grad_ptr;
    const int* grad_row;
    const float* grad_w;
    const float* grad_ws;
    const int* grad_pc;  // null when no run is plastic
    int G;
    T* gdrive;
    // electrical coupling (lif.gap): gap_col[neuron] is its row in vgap or -1, gap_ptr/gap_row/gap_g
    // each coupled cell's partners by their row with the pair's nS, gap_sp the depolarizing spikelet
    // conductance pulse (nS, picrotoxin/mecamylamine-insensitive) delivered on partner spike,
    // gap_nrn[Gc] each coupled row's neuron index, and vgap [2][Gc][B] each coupled cell's voltage
    // at its delay block's first step, by the block's parity.
    const int* gap_col;
    const int* gap_ptr;
    const int* gap_row;
    const float* gap_g;
    const float* gap_sp;
    const int* gap_nrn;
    int Gc;
    T* vgap;
    // multi-block axonal conduction delays (1 = local/default, 2..LONG_SLOTS = long-axon pathways):
    // delay_blk[n] per sender, and long_ring [B][LONG_SLOTS][cap_long] carrying delayed spikes
    const int* delay_blk;
    int* long_nrn;
    int* long_step;
    T* long_x;
    T* long_x2;
    int* long_n;
    int long_slots, cap_long, has_long;
    // plastic edges: plastic_col[pushed edge] is its row in eff or -1, eff [P][B] the run's float32
    // efficacy on the edge's fast weight (lif.conductances); both null when no run is plastic.
    // pushed_of_eff [P] is the pushed edge of each row, or -1: the rule phase scatters a KC
    // row's plastic edges itself once it has composed the row's efficacy
    const int* plastic_col;
    float* eff;  // the rule phase rewrites a composed row's edges here
    const int* pushed_of_eff;
    // edge_x [pushed edge]: a fast edge's release factor, fixed where >= 0, the sender's second
    // resource x2 at -2, its own x at -1; null when the graph sets none (Connectome.edge_x)
    const float* edge_x;
    // CTA 0's nanoseconds per phase over the launch, summed per block (gpu_probe --split):
    // the scan, the first barrier, the lanes, the scatter, the second barrier, the rule, then
    // the blocks, the prologue and the block's active lanes
    unsigned long long* clocks;
    RuleIn rule;  // advanced in its own phase each block, behind the block's grid syncs
};
enum Clock {
    CL_SCAN, CL_GATHER, CL_LANES, CL_SCATTER, CL_BARRIER, CL_RULE, CL_BLOCKS, CL_PROLOGUE, CL_ACTIVE,
    CL_FIELDS
};

// Returns a cudaError_t; the launcher in kernel.cu, called from binding.cpp.
int advance_pairs(const Pairs& p, const double* consts, double t, bool camp_on, bool ip3_on,
                  char* moved, cudaStream_t stream);
// The launch's end: every pair swept to `t`, then every row composed onto `w` and `eff`.
int finish_rule(const RuleIn& r, float* eff, int B, double t, cudaStream_t stream);
// The bulk pass: every (group, run) through the launch's events, then every (KC row, run).
int replay_rule(const RuleIn& r, const Replay& q, int B, cudaStream_t stream);
int grid_blocks(bool f64);  // the cooperative grid this build resolves to, 0 if it does not fit
int launch_f32(const Batch<float>& p, cudaStream_t stream, const char** what);
int launch_f64(const Batch<double>& p, cudaStream_t stream, const char** what);
