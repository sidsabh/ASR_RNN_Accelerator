# FPGA LSTM Accelerator - Implementation Plan (Redesign)

**Date**: 2025-12-03
**Branch**: `redesign`
**Goal**: Build a clean, minimal LSTM accelerator for simulation with proper top-down design

---

## 1. Project Overview

### 1.1 Objective
Implement a single-layer LSTM cell in SystemVerilog that:
- Computes new hidden state `h_t` and cell state `c_t` from inputs
- Uses fixed-point arithmetic throughout
- Matches a Python reference model exactly
- Is verifiable via cocotb simulation

### 1.2 Scope (Minimal MVP)
**IN SCOPE:**
- Single LSTM layer (4 gates: i, f, o, g)
- Standard LSTM equations (no peephole connections)
- Fixed dimensions: 256 hidden, 123 input
- Fixed-point arithmetic (8-bit weights/activations, 16-bit cell state)
- LUT-based activation functions (sigmoid, tanh)
- Cocotb-based verification

**OUT OF SCOPE (Future):**
- Multi-layer stacking
- Peephole connections
- Variable dimensions
- Real FPGA synthesis/deployment
- Beam search decoder
- Software integration

### 1.3 Key Constraint
**Simulation only** - No synthesis constraints, can use arbitrary memory sizes

---

## 2. LSTM Algorithm

### 2.1 Standard LSTM Equations

Given:
- `x[123]`: input vector (current time step)
- `h_prev[256]`: previous hidden state
- `c_prev[256]`: previous cell state
- Per-gate weights and biases (f, g, i, o)

Compute:

```
For each gate g ∈ {i, f, o, g}:
    pre_g[256] = W_ih_g[256×123] × x[123] + W_hh_g[256×256] × h_prev[256] + bias_g[256]

i = sigmoid(pre_i)  // Input gate
f = sigmoid(pre_f)  // Forget gate
o = sigmoid(pre_o)  // Output gate
g = tanh(pre_g)     // Candidate cell state

c_t = f ⊙ c_prev + i ⊙ g    // ⊙ = element-wise multiply
h_t = o ⊙ tanh(c_t)
```

### 2.2 Computational Breakdown

**Step 1: Matrix-Vector Multiplications (4 gates)**
- Each gate requires: `W_ih × x` + `W_hh × h_prev` + `bias`
- Total MACs per gate: 256 × (123 + 256) = 256 × 379 = 97,024 MACs
- Total MACs for all 4 gates: **388,096 MACs**

**Step 2: Activation Functions (3 calls)**
- sigmoid(pre_i), sigmoid(pre_f), sigmoid(pre_o): 3 × 256 = 768 lookups
- tanh(pre_g), tanh(c_t): 2 × 256 = 512 lookups
- Total: **1,280 LUT lookups**

**Step 3: Element-wise Operations**
- 4 element-wise multiplies (f⊙c_prev, i⊙g, o⊙tanh(c_t))
- 1 element-wise add (f⊙c_prev + i⊙g)
- Total: 256 × 5 = **1,280 operations**

---

## 3. Data Representation

### 3.1 Fixed-Point Formats

| Data Type | Bit Width | Format | Range | Precision |
|-----------|-----------|--------|-------|-----------|
| Weights (W) | 8-bit | Q3.5 | [-4, 4) | 1/32 = 0.03125 |
| Activations (x, h) | 8-bit | Q3.5 | [-4, 4) | 1/32 = 0.03125 |
| Cell state (c) | 16-bit | Q6.10 | [-32, 32) | 1/1024 ≈ 0.001 |
| Gate outputs (σ, tanh) | 8-bit | Q0.8 (σ), Q1.7 (tanh) | [0,1), [-1,1) | 1/256, 1/128 |
| MAC accumulator | 32-bit | Q22.10 | [-2M, 2M) | 1/1024 ≈ 0.001 |

**Format notation:**
- Q3.5 = 3 integer bits + 5 fractional bits (sign bit is implicit)
- Q0.8 = 0 integer bits + 8 fractional bits (unsigned, for sigmoid)
- Q1.7 = 1 integer bit + 7 fractional bits (signed, for tanh)

### 3.2 Fixed-Point Arithmetic Rules

**Multiplication:**
```
(Q3.5) × (Q3.5) = Q6.10 (16-bit intermediate)
→ Accumulate in Q22.10 (32-bit, sign-extended from Q6.10)
→ Round to Q3.5 (8-bit) for final gate output, or Q6.10 for cell state
```

**Addition:**
```
(Q3.5) + (Q3.5) = Q3.5 (with saturation/clipping)
(Q6.10) + (Q6.10) = Q6.10 (for cell state updates)
```

**Rounding:**
- Use round-to-nearest-even for all conversions
- Saturate on overflow/underflow

**LUT Input Scaling:**
- Pre-activation values (Q3.5) → scale to LUT address range [0, 255]
- Map [-8, 8) → [0, 255] for 256-entry LUT

### 3.3 Data Type Definitions (SystemVerilog)

```systemverilog
typedef logic signed [7:0]  weight_t;    // Q3.5
typedef logic signed [7:0]  act_t;       // Q3.5
typedef logic signed [15:0] cell_t;      // Q6.10
typedef logic signed [7:0]  gate_t;      // Q0.8 or Q1.7
typedef logic signed [31:0] acc_t;       // Q22.10
```

---

## 4. Development Approach

### 4.1 Three-Phase Strategy

**Phase 1: Python Reference Model**
1. Implement LSTM in pure Python with fixed-point arithmetic
2. Use NumPy int arrays (no floating point!)
3. Manually implement rounding, saturation, LUTs
4. Verify correctness with known test vectors
5. **Deliverable**: `model/lstm_reference.py`

**Phase 2: Verilog Implementation**
1. Design top-level interface (inputs/outputs)
2. Implement submodules (PE, PE array, controller, EPU)
3. Match Python reference bit-exact
4. **Deliverable**: `rtl/lstm_core.sv` + submodules

**Phase 3: Cocotb Verification**
1. Load weights from Python into Verilog memory
2. Run same test vectors through both models
3. Compare outputs bit-by-bit
4. **Deliverable**: `tests/test_lstm_core.py`

### 4.2 Why Python First?

**Benefits:**
- Rapid prototyping and debugging
- Easy to experiment with quantization schemes
- Reference for Verilog (golden model)
- ML team can validate against their framework
- Can generate test vectors automatically

**Python = Single Source of Truth**

---

## 5. Architecture Design

### 5.1 Top-Level Block Diagram

```
                    ┌─────────────────────────────────────┐
                    │         LSTM Core                   │
                    │                                     │
    x[123]  ────────┤ Input Buffer                        │
    h_prev[256] ────┤                                     │
    c_prev[256] ────┤                                     │
                    │   ┌─────────────────────────────┐   │
    Weights     ────┤───│ Weight Memory               │   │
    (external)      │   │ - W_ih: 4 × [256×123]       │   │
                    │   │ - W_hh: 4 × [256×256]       │   │
                    │   │ - bias: 4 × [256]           │   │
                    │   └─────────────────────────────┘   │
                    │            │                         │
                    │   ┌─────────────────────────────┐   │
                    │   │ Controller FSM              │   │
                    │   │ - Sequencing                │   │
                    │   │ - Address generation        │   │
                    │   └─────────────────────────────┘   │
                    │            │                         │
                    │   ┌─────────────────────────────┐   │
                    │   │ PE Array (N_PE PEs)         │   │
                    │   │ - Matrix-vector multiply    │   │
                    │   │ - Parallel MACs             │   │
                    │   └─────────────────────────────┘   │
                    │            │                         │
                    │   ┌─────────────────────────────┐   │
                    │   │ Element-wise Processing     │   │
                    │   │ - Sigmoid/Tanh LUTs         │   │
                    │   │ - Gate operations           │   │
                    │   │ - Cell/hidden update        │   │
                    │   └─────────────────────────────┘   │
                    │            │                         │
    h_t[256]    ────┤────────────┴───── Output Buffer     │
    c_t[256]    ────┤                                     │
                    │                                     │
                    └─────────────────────────────────────┘
```

### 5.2 Module Hierarchy

```
lstm_core (top)
├── weight_memory
│   ├── W_ih_mem [4 gates × 256 × 123]
│   ├── W_hh_mem [4 gates × 256 × 256]
│   └── bias_mem [4 gates × 256]
├── controller
│   └── FSM for sequencing gates and operations
├── pe_array
│   └── N_PE × pe (processing element)
│       └── mac (multiply-accumulate unit)
├── epu (element-wise processing unit)
│   ├── sigmoid_lut
│   ├── tanh_lut
│   └── elementwise_ops (multiply, add)
└── state_registers
    ├── h_prev_reg, h_t_reg
    └── c_prev_reg, c_t_reg
```

### 5.3 Processing Element (PE) Design

Each PE performs one MAC operation per cycle:

```systemverilog
module pe (
    input  logic clk,
    input  logic rst_n,
    input  logic enable,
    input  weight_t weight,  // 8-bit
    input  act_t    data,    // 8-bit
    input  acc_t    acc_in,  // 32-bit accumulator
    output acc_t    acc_out
);

// acc_out = acc_in + (weight × data)
// Multiplication produces 16-bit, extended to 32-bit for accumulation

endmodule
```

### 5.4 PE Array Design

Parallelizes computation across output dimension:

```systemverilog
module pe_array #(
    parameter N_PE = 32  // Number of parallel PEs
)(
    input  logic clk,
    input  logic rst_n,
    input  logic enable,
    input  weight_t weights [N_PE],
    input  act_t    data,        // Broadcast to all PEs
    input  acc_t    acc_in [N_PE],
    output acc_t    acc_out [N_PE]
);

// All PEs compute in parallel
// Each PE handles one output element

endmodule
```

**Throughput:**
- With N_PE = 32: processes 32 outputs in parallel
- Total MVM time = ceil(256 / 32) × (123 + 256) = 8 × 379 = 3,032 cycles per gate
- 4 gates = 12,128 cycles + activation/elementwise overhead

### 5.5 Element-wise Processing Unit (EPU)

Handles activation functions and gate operations:

```systemverilog
module epu (
    input  logic clk,
    input  logic rst_n,

    // Inputs (one element per cycle)
    input  act_t pre_i, pre_f, pre_o, pre_g,
    input  cell_t c_prev,

    // Outputs
    output cell_t c_t,
    output act_t  h_t
);

// Pipeline:
// Stage 1: LUT lookups (sigmoid/tanh)
// Stage 2: Element-wise multiply
// Stage 3: Element-wise add

endmodule
```

### 5.6 Controller FSM

Sequences the entire LSTM computation:

```
IDLE → GATE_I → GATE_F → GATE_O → GATE_G → EPU → DONE
         ↓        ↓        ↓        ↓        ↓
      MVM_IH   MVM_IH   MVM_IH   MVM_IH   Cell/hidden
      MVM_HH   MVM_HH   MVM_HH   MVM_HH   update
      ADD_BIAS ADD_BIAS ADD_BIAS ADD_BIAS (256 cycles)
```

Each MVM state:
1. Generate addresses for weights
2. Stream data through PE array
3. Accumulate results

---

## 6. Memory Layout

### 6.1 Weight Memory Organization

**Total memory required:**
```
W_ih: 4 gates × 256 × 123 × 1 byte = 125,952 bytes (~123 KB)
W_hh: 4 gates × 256 × 256 × 1 byte = 262,144 bytes (256 KB)
bias: 4 gates × 256 × 1 byte       = 1,024 bytes   (1 KB)
────────────────────────────────────────────────────────────
Total:                               389,120 bytes (~380 KB)
```

**Memory structure (simulation):**
```systemverilog
// Flattened arrays for cocotb access
logic [7:0] W_ih_mem [0:125951];  // [gate][out_idx][in_idx]
logic [7:0] W_hh_mem [0:262143];  // [gate][out_idx][hidden_idx]
logic [7:0] bias_mem [0:1023];    // [gate][out_idx]
```

**Indexing:**
```
W_ih address = gate_idx * (256 * 123) + out_idx * 123 + in_idx
W_hh address = gate_idx * (256 * 256) + out_idx * 256 + hidden_idx
bias address = gate_idx * 256 + out_idx
```

### 6.2 Activation Memory

**Dynamic buffers:**
```
x_buf[123]:      Input vector (8-bit each = 123 bytes)
h_prev_buf[256]: Previous hidden (8-bit each = 256 bytes)
c_prev_buf[256]: Previous cell (16-bit each = 512 bytes)

Gate buffers (intermediate):
pre_i[256], pre_f[256], pre_o[256], pre_g[256]: 4 × 256 bytes
i[256], f[256], o[256], g[256]:                 4 × 256 bytes

c_t_buf[256]:    New cell state (16-bit = 512 bytes)
h_t_buf[256]:    New hidden state (8-bit = 256 bytes)
```

### 6.3 Cocotb Weight Loading

Python testbench loads weights into Verilog memory:

```python
# Load weights from ML team
weights = load_quantized_weights("weights.pkl")

# Pack into memory layout
W_ih_packed = pack_W_ih(weights)  # Shape: (125952,)
W_hh_packed = pack_W_hh(weights)  # Shape: (262144,)
bias_packed = pack_bias(weights)  # Shape: (1024,)

# Load into DUT
for i, val in enumerate(W_ih_packed):
    dut.W_ih_mem[i].value = int(val)
```

---

## 7. Top-Level Interface

### 7.1 Module Ports

```systemverilog
module lstm_core #(
    parameter INPUT_SIZE  = 123,
    parameter HIDDEN_SIZE = 256,
    parameter N_PE        = 32
)(
    // Clock and reset
    input  logic clk,
    input  logic rst_n,

    // Control
    input  logic start,       // Pulse to begin computation
    output logic done,        // Pulse when h_t, c_t ready
    output logic busy,        // High during computation

    // Input data (loaded before start)
    input  act_t  x [INPUT_SIZE],         // Current input
    input  act_t  h_prev [HIDDEN_SIZE],   // Previous hidden state
    input  cell_t c_prev [HIDDEN_SIZE],   // Previous cell state

    // Output data (valid when done=1)
    output act_t  h_t [HIDDEN_SIZE],      // New hidden state
    output cell_t c_t [HIDDEN_SIZE],      // New cell state

    // Weight memory interface (loaded at init via cocotb)
    // Exposed as arrays for direct testbench access
    input weight_t W_ih_mem [4*HIDDEN_SIZE*INPUT_SIZE],
    input weight_t W_hh_mem [4*HIDDEN_SIZE*HIDDEN_SIZE],
    input weight_t bias_mem [4*HIDDEN_SIZE]
);

// Internal computation

endmodule
```

### 7.2 Timing Diagram

```
        ┌───┐   ┌───┐   ┌───┐   ┌───┐
clk   ──┘   └───┘   └───┘   └───┘   └──
        ___________________________
start  ────────┐_______________________  (pulse for 1 cycle)
                 _____________________
busy   ─────────────────────┐________   (high during computation)
                             │
                             │  (N cycles)
                             │
        _____________________  ______
done   ─────────────────────┴┴────────  (pulse for 1 cycle)

x      ════════XXXXXXXXXXXX════════════  (stable before start)
h_prev ════════XXXXXXXXXXXX════════════
c_prev ════════XXXXXXXXXXXX════════════

h_t    ════════════════════XXXXXXXXX══  (valid when done)
c_t    ════════════════════XXXXXXXXX══
```

### 7.3 Usage Protocol

1. **Initialization:** Load weights into memory arrays via cocotb
2. **Per time step:**
   - Load x, h_prev, c_prev
   - Assert `start` for 1 cycle
   - Wait for `done` pulse
   - Read h_t, c_t outputs
   - Optionally: copy h_t → h_prev, c_t → c_prev for next step

---

## 8. Testing Strategy

### 8.1 Python Reference Model Tests

**File:** `tests/test_reference_model.py`

1. **Unit tests:**
   - Fixed-point multiply/add with known values
   - LUT lookups (sigmoid/tanh) vs floating-point
   - Single-gate MVM with small matrices

2. **Integration tests:**
   - Full LSTM forward pass with random inputs
   - Multi-step sequence (h_t feeds back to h_prev)
   - Edge cases: zero inputs, saturating values

### 8.2 Verilog Unit Tests

**Files:** `tests/test_pe.py`, `tests/test_pe_array.py`, `tests/test_epu.py`

1. **PE test:**
   - Single MAC operation
   - Accumulation over multiple cycles
   - Overflow/saturation behavior

2. **PE Array test:**
   - Parallel MACs with same input, different weights
   - Full matrix-vector multiply (small size)

3. **EPU test:**
   - LUT lookups match Python reference
   - Element-wise operations
   - Full gate computation pipeline

### 8.3 System-Level Tests

**File:** `tests/test_lstm_core.py`

1. **Single time step:**
   - Load weights, x, h_prev, c_prev
   - Run LSTM core
   - Compare h_t, c_t with Python reference (bit-exact)

2. **Multi time step:**
   - Run sequence of 10 steps
   - Feed h_t → h_prev for next step
   - Verify state evolution matches reference

3. **Edge cases:**
   - Zero initialization (h_prev=0, c_prev=0)
   - Large values (near saturation)
   - Randomized input sequences

### 8.4 Test Data Sources

**Option 1: Random synthetic data**
- Generate random quantized weights/inputs
- Fast to create, easy to debug
- Good for catching bugs

**Option 2: ML team's real weights**
- Use actual trained LSTM weights
- More realistic but harder to debug
- Use for final validation

**Strategy:** Start with Option 1, graduate to Option 2

---

## 9. File Structure

```
ASR_RNN_Accelerator/
├── IMPLEMENTATION_PLAN.md         (this document)
├── Makefile                        (build/test targets)
├── model/
│   ├── fixed_point.py             (quantization utilities)
│   └── lstm_reference.py          (Python golden model)
├── rtl/
│   ├── lstm_core.sv               (top-level)
│   ├── pe.sv                      (processing element)
│   ├── pe_array.sv                (PE array)
│   ├── epu.sv                     (element-wise processing)
│   ├── controller.sv              (FSM)
│   ├── sigmoid_lut.sv             (LUT module)
│   ├── tanh_lut.sv                (LUT module)
│   └── types.svh                  (type definitions)
├── tests/
│   ├── test_reference_model.py    (Python model tests)
│   ├── test_pe.py                 (PE cocotb test)
│   ├── test_pe_array.py           (PE array cocotb test)
│   ├── test_epu.py                (EPU cocotb test)
│   └── test_lstm_core.py          (system-level cocotb test)
├── scripts/
│   ├── gen_sigmoid_lut.py         (generate sigmoid LUT)
│   ├── gen_tanh_lut.py            (generate tanh LUT)
│   └── pack_weights.py            (pack ML weights for testbench)
└── data/
    ├── sigmoid_lut.hex            (LUT data)
    └── tanh_lut.hex               (LUT data)
```

---

## 10. Implementation Checklist

### Phase 1: Python Reference Model
- [ ] `model/fixed_point.py`: Quantization utilities
  - [ ] Float to Q3.5, Q6.10 conversion
  - [ ] Fixed-point multiply with rounding
  - [ ] Fixed-point add with saturation
  - [ ] Bit manipulation helpers
- [ ] `model/lstm_reference.py`: LSTM implementation
  - [ ] Weight storage structure
  - [ ] Matrix-vector multiply (fixed-point)
  - [ ] Sigmoid LUT (256 entries)
  - [ ] Tanh LUT (256 entries)
  - [ ] LSTM forward pass
- [ ] `tests/test_reference_model.py`: Validation
  - [ ] Unit tests for fixed-point ops
  - [ ] LUT accuracy tests
  - [ ] Full forward pass test
  - [ ] Multi-step sequence test

### Phase 2: Verilog Implementation
- [ ] `rtl/types.svh`: Type definitions
- [ ] `rtl/pe.sv`: Processing element
  - [ ] MAC operation
  - [ ] Accumulator
- [ ] `tests/test_pe.py`: PE verification
- [ ] `rtl/pe_array.sv`: PE array
  - [ ] Parallel PEs
  - [ ] Broadcast input
- [ ] `tests/test_pe_array.py`: Array verification
- [ ] `scripts/gen_sigmoid_lut.py`: Generate LUT hex file
- [ ] `scripts/gen_tanh_lut.py`: Generate LUT hex file
- [ ] `rtl/sigmoid_lut.sv`: Sigmoid lookup
- [ ] `rtl/tanh_lut.sv`: Tanh lookup
- [ ] `rtl/epu.sv`: Element-wise processing
  - [ ] LUT interfaces
  - [ ] Gate operations
  - [ ] Cell/hidden update
- [ ] `tests/test_epu.py`: EPU verification
- [ ] `rtl/controller.sv`: FSM
  - [ ] State machine
  - [ ] Address generation
  - [ ] Sequencing logic
- [ ] `rtl/lstm_core.sv`: Top-level integration
  - [ ] Weight memory
  - [ ] Module instantiation
  - [ ] Control flow
- [ ] `tests/test_lstm_core.py`: System verification

### Phase 3: Final Validation
- [ ] Test with random synthetic data
- [ ] Test with ML team's real weights
- [ ] Multi-step sequence validation
- [ ] Performance profiling (cycle counts)
- [ ] Documentation updates

---

## 11. Success Criteria

### Functional Correctness
- [ ] Python reference model matches floating-point LSTM (within quantization error)
- [ ] Verilog implementation matches Python reference bit-exact
- [ ] All cocotb tests pass
- [ ] Can run multi-step sequences without state corruption

### Performance
- [ ] Cycle count per time step: < 15,000 cycles (with N_PE=32)
- [ ] No timing violations in simulation
- [ ] Memory footprint: < 400 KB

### Code Quality
- [ ] Clean module interfaces
- [ ] Well-commented code
- [ ] Follows SystemVerilog best practices
- [ ] Testbenches have good coverage

---

## 12. Timeline Estimate

This is a rough estimate for planning purposes (no hard deadlines):

| Phase | Tasks | Estimated Effort |
|-------|-------|-----------------|
| Phase 1 | Python reference model | 2-3 days |
| Phase 2 | Verilog implementation | 5-7 days |
| Phase 3 | Final validation | 1-2 days |
| **Total** | | **~10 days** |

Actual time may vary based on debugging needs and iteration.

---

## 13. Open Questions

1. **Activation quantization scheme:**
   - Should sigmoid output be Q0.8 (unsigned) or Q1.7 (signed)?
   - Current plan: Q0.8 for sigmoid, Q1.7 for tanh

2. **Bias addition timing:**
   - Add bias during accumulation or after MVM?
   - Current plan: After MVM (simpler control)

3. **State feedback:**
   - Should h_t/c_t automatically feed to h_prev/c_prev?
   - Current plan: No (testbench controls explicitly)

4. **Weight format from ML team:**
   - Confirm they provide int8 arrays already quantized
   - Need to define file format (.pkl, .npy, .csv?)

5. **Peephole connections (future):**
   - Will ML team ever need these?
   - If yes, how to extend architecture?

---

## 14. References

- **Paper**: [FPGA-based Low-power Speech Recognition with RNNs](https://arxiv.org/pdf/1610.00552)
- **LSTM Tutorial**: https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- **Fixed-point arithmetic**: https://en.wikipedia.org/wiki/Q_(number_format)
- **Cocotb docs**: https://docs.cocotb.org/

---

**Next Step**: Begin implementation of Python reference model (`model/lstm_reference.py`)
