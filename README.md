# ASR RNN Accelerator

FPGA-based 3-layer LSTM accelerator for automatic speech recognition (ASR).

## Architecture

This project implements a **quantized 3-layer LSTM stack** in SystemVerilog, designed for speech recognition on Xilinx Zynq-7020 FPGAs. The design includes:

- **3-Layer LSTM Stack**: 123 → 256 → 256 → 256 (input → hidden layers)
- **Parallel Architecture**: 64 parallel Processing Elements (PEs) for matrix-vector multiplication
- **Quantized Fixed-Point**: 6-bit weights (Q5.0), 8-bit activations (Q3.5), 16-bit cell states (Q6.10)
- **LUT-based Nonlinearities**: 512-entry lookup tables for sigmoid/tanh activation functions
- **Verified with Real Weights**: PyTorch-trained model quantized and tested end-to-end

## Project Structure

```
ASR_RNN_Accelerator/
├── rtl/                         # Hardware implementation
│   ├── types.svh               # Type definitions (act_t, weight_t, cell_t)
│   ├── pe.sv                   # Processing Element (6-bit × 8-bit MAC)
│   ├── pe_array.sv             # Systolic array (64 PEs)
│   ├── lut.sv                  # Sigmoid/tanh LUTs
│   ├── lstm_epu.sv             # LSTM gate operations (element-wise)
│   ├── lstm_cell.sv            # Single LSTM cell
│   ├── rnn_top.sv              # Single-layer LSTM (configurable size)
│   ├── rnn_stack.sv            # 3-layer LSTM stack (123→256→256→256)
│   └── data/                   # Generated LUT hex files
│       ├── sigmoid.hex
│       └── tanh.hex
├── model/                       # Python reference implementation
│   ├── fixed_point.py          # Quantization utilities
│   ├── lstm_reference.py       # Single-layer LSTM (matches RTL)
│   ├── lstm_stack.py           # 3-layer LSTM stack (matches RTL)
│   └── activation_luts.py      # LUT generation
├── tests/                       # CocoTB testbenches
│   ├── test_pe.py              # MAC unit tests
│   ├── test_pe_array.py        # Systolic array tests
│   ├── test_lut.py             # LUT accuracy tests
│   ├── test_lstm_epu.py        # Gate operation tests
│   ├── test_lstm_cell.py       # Single LSTM cell tests
│   ├── test_rnn_top.py         # Single-layer end-to-end tests
│   ├── test_rnn_stack.py       # 3-layer stack tests
│   ├── test_reference_model.py # Python model verification
│   └── test_*.py               # Additional test configurations
├── scripts/
│   ├── gen_lut.py              # Generate sigmoid/tanh LUTs
│   ├── synth_rnn_top.tcl       # Vivado synthesis script
│   └── compare_outputs.py      # RTL vs Python comparison
├── ASR.ipynb                    # Speech recognition model training
├── ASR_QAT.ipynb               # Quantization-aware training (QAT)
└── Makefile                    # Build system
```

## Getting Started

### Prerequisites

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install cocotb cocotb-bus pytest numpy torch torchaudio

# Verilog simulator (Verilator)
sudo apt-get install verilator 

# For synthesis: Vivado 2025.1
source /path/to/Xilinx/Vivado/2025.1/settings64.sh
```

### Running Tests

```bash
# Run all tests
make test-all

# Individual component tests
make test-pe          # Processing Element (MAC)
make test-pe-array    # Systolic array (parallel MACs)
make test-lut         # Sigmoid/tanh LUTs
make test-epu         # LSTM gate operations
make test-lstm-cell   # Complete LSTM cell

# End-to-end tests
make test-rnn-top           # Single layer (small config)
make test-rnn-top-large     # Single layer (123→256)
make test-rnn-top-real      # Single layer with real weights
make test-rnn-stack         # 3-layer stack (123→256→256→256)

# Python reference model
make test-ref
```

## Test Coverage

| Component | Test | Verification |
|-----------|------|--------------|
| **Processing Element** | `test_pe.py` | 6-bit × 8-bit MAC, saturation, bias |
| **PE Array** | `test_pe_array.py` | Parallel MACs, data distribution |
| **Activation LUTs** | `test_lut.py` | Sigmoid/tanh accuracy vs NumPy |
| **LSTM Gates** | `test_lstm_epu.py` | Element-wise ops (⊙, ⊕, tanh) |
| **LSTM Cell** | `test_lstm_cell.py` | Single timestep computation |
| **Single Layer** | `test_rnn_top.py` | Matrix-vector ops, state updates |
| **3-Layer Stack** | `test_rnn_stack.py` | Multi-layer forward pass |
| **Python Model** | `test_reference_model.py` | Fixed-point vs PyTorch |

All tests verify **bit-exact** matching between RTL and Python reference models.

## FPGA Synthesis

Synthesize for Xilinx Zynq-7020 (xc7z020clg484-1):

```bash
source /home/$USER/Xilinx/2025.1/Vivado/settings64.sh
vivado -mode batch -source scripts/synth_rnn_top.tcl
```

**Current Configuration** (test build):
- INPUT_SIZE = 16
- HIDDEN_SIZE = 32
- N_PE = 8

**Generated Reports:**
- `reports/utilization_synth.txt` - Resource usage
- `reports/timing_synth.txt` - Critical paths, max frequency
- `reports/power_synth.txt` - Power estimates
- `reports/rnn_top_schematic.{pdf,png}` - Block diagrams

### Resource Utilization (Test Config)

Synthesized for Zynq-7020 with small dimensions (16→32, 8 PEs):

| Resource | Used | Available | Utilization |
|----------|------|-----------|-------------|
| LUTs | 376 | 53,200 | 0.7% |
| FFs | 714 | 106,400 | 0.7% |
| BRAM | 0 | 140 | 0% |
| DSP Blocks | 1 | 220 | 0.5% |

> **Note**: Full-scale synthesis (123→256→256→256) requires BRAM-based weight storage. Current implementation uses registers for small test configurations.

## Implementation Details

### Fixed-Point Formats

| Data Type | Format | Range | Precision | Usage |
|-----------|--------|-------|-----------|-------|
| **Weights** | Q5.0 (6-bit) | -32 to 31 | 1.0 | W_x, W_h, bias |
| **Activations** | Q3.5 (8-bit) | -8 to 7.96875 | 0.03125 | x, h, gate outputs |
| **Cell State** | Q6.10 (16-bit) | -64 to 63.999 | 0.001 | c (internal) |
| **Pre-activation** | Q13.3 (16-bit) | -8192 to 8191.875 | 0.125 | W@x accumulation |

### PE Array Operation

Matrix-vector multiplication **y = W @ x** where W is [256×123]:
1. **Broadcast**: Input vector `x` distributed to all 64 PEs
2. **Stream Weights**: W rows streamed sequentially (123 cycles per row)
3. **Accumulate**: Each PE computes partial sums
4. **Output**: 256 elements computed in ⌈256/64⌉ = 4 blocks

### LSTM Computation Flow

```
1. Pre-activation:  z = W_x @ x + W_h @ h_prev + bias  [Matrix-vector, 64 PEs]
2. Gate operations: f,i,o = sigmoid(z), g = tanh(z)    [LUT lookups]
3. Cell update:     c = f ⊙ c_prev + i ⊙ g             [Element-wise]
4. Hidden output:   h = o ⊙ tanh(c)                     [Element-wise]
```

## Training Pipeline

See `ASR.ipynb` and `ASR_QAT.ipynb` for:
1. **Dataset**: TIMIT speech corpus preprocessing
2. **Training**: PyTorch LSTM with 32-bit floats
3. **Quantization-Aware Training (QAT)**: Fine-tune with simulated quantization
4. **Weight Export**: Quantize to 6-bit integers, save to `.npy` files
5. **RTL Testing**: Load quantized weights into CocoTB tests

## Design Choices

### Why 8-bit Weights?
- **Memory Efficiency**: 4× reduction vs 32-bit floats (579 KB → 96 KB for full model)

### Why PE Array?
- **Throughput**: 64 parallel MACs per cycle
- **Latency**: Compute 256×123 matrix-vector in ~500 cycles (5 µs @ 100 MHz)
- **Scalability**: N_PE configurable (trade area vs speed)

### Why LUTs for Activations?
- **Fast**: 1-cycle lookup vs multi-cycle CORDIC
- **Accurate**: <0.01 max error with 512 entries
- **Compact**: 2× 512×8-bit = 1 KB total

## Known Limitations

1. **Weight Storage**: Current implementation uses registers. Full-scale (123→256×3 layers) requires **579 KB** of weights:
   - Exceeds Vivado's 1 Mbit register limit
   - Solution: Refactor to BRAM-based storage (140 BRAMs available)

2. **I/O Constraints**: rnn_stack has ~7000 ports, exceeds xc7z020's 200 physical I/Os:
   - Current synthesis uses Out-of-Context (OOC) mode
   - Production design needs AXI-Stream interface

3. **No Multi-Timestep**: Current design processes 1 timestep per `start` pulse:
   - Requires external controller for sequence processing
   - Future: Add FSM for autonomous sequence handling

## Future Work

- [ ] BRAM-based weight storage for full-scale synthesis
- [ ] AXI4-Stream interface for system integration
- [ ] Multi-timestep sequence processing FSM
- [ ] Timing optimization (target 200+ MHz)
- [ ] Power analysis with realistic switching activity
- [ ] Comparison with CPU/GPU inference latency

## Performance Estimates

**Projected Performance** (123→256×3, 100 MHz, 64 PEs):

| Operation | Cycles | Latency |
|-----------|--------|---------|
| Layer 0 (123→256) | ~500 | 5 µs |
| Layer 1 (256→256) | ~1000 | 10 µs |
| Layer 2 (256→256) | ~1000 | 10 µs |
| **Total (1 timestep)** | **~2500** | **25 µs** |
| **Throughput** | | **40,000 frames/sec** |

Speech recognition typically needs ~100 frames/sec → **400× real-time headroom**.

## License

MIT
