# ASR RNN Accelerator

FPGA-based Recurrent Neural Network accelerator for speech recognition.

The repo includes full test coverage from unit to integration:

Test	Module	Purpose
test_pe	pe.sv	MAC correctness, bias behavior, wrapping
test_pe_array	pe_array.sv	Packed array indexing, parallel MACs
test_lstm_epu	lstm_epu.sv	Nonlinearities, fixed-point math, LUTs
test_lstm_ref	Python	PyTorch vs fixed-point reference
test_rnn_top	rnn_top.sv	Full end-to-end LSTM cycle
Running everything:
make test-all


Each module is tested independently and then integrated.

## Directory Structure

```
ASR_RNN_Accelerator/
├── rtl/                    # RTL source files
│   ├── pe.sv              # Processing Element
│   ├── pe_array.sv        # PE Array
│   ├── lstm_epu.sv        # LSTM Extra Processing Unit
│   ├── lut.sv             # Activation function LUTs
│   ├── bram_controller.sv # Memory controller
│   ├── rnn_top.sv         # Top-level integration
│   ├── data/              # LUT hex files
│   └── legacy/            # Old test modules
├── model/                  # Python reference model
│   ├── fixed_point.py     # Fixed-point utilities
│   └── lstm_ref.py        # LSTM reference implementation
├── tests/                  # Cocotb testbenches
│   ├── test_pe.py
│   ├── test_pe_array.py
│   ├── test_lstm_epu.py
│   ├── test_lstm_ref.py
│   └── test_rnn_top.py
├── scripts/                # Utility scripts
│   └── gen_lut.py         # LUT generation
├── ASR.ipynb              # Jupyter notebook (software baseline)
└── Makefile               # Build configuration
```

## Running Tests

```bash
# Setup environment
export PATH=$PWD/.venv/bin:$PATH

# Individual module tests
make COCOTB_TEST_MODULES=tests.test_pe TOPLEVEL=pe VERILOG_SOURCES=rtl/pe.sv
make COCOTB_TEST_MODULES=tests.test_pe_array TOPLEVEL=pe_array VERILOG_SOURCES="rtl/pe.sv rtl/pe_array.sv"
make COCOTB_TEST_MODULES=tests.test_lstm_epu TOPLEVEL=lstm_epu VERILOG_SOURCES="rtl/lstm_epu.sv rtl/lut.sv"

# Software reference test
.venv/bin/python3 tests/test_lstm_ref.py
```

## Implementation Details

See [walkthrough.md](.gemini/antigravity/brain/a5f6d85f-6b6e-4365-97ea-64f5cc2fb64a/walkthrough.md) for detailed implementation notes.