import numpy as np
import os

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def gen_lut(func, filename, width=8, frac_bits=5, out_frac_bits=7, signed_out=False):
    # Input range: -4 to 4 approx (based on 8-bit input with 5 frac bits)
    # Address is 8-bit signed: -128 to 127
    # Value = addr / 2^frac_bits

    with open(filename, 'w') as f:
        for i in range(256):
            # Convert index to signed 8-bit integer
            val_int = i if i < 128 else i - 256
            val_float = val_int / (2**frac_bits)

            res_float = func(val_float)

            # Quantize output
            # Output format specified by out_frac_bits:
            # Sigmoid: Q0.8 -> scale 256. Range 0..255.
            # Tanh: Q1.7 (signed) -> scale 128. Range -128..127.

            if signed_out:
                scale = 2**out_frac_bits
                res_int = int(np.round(res_float * scale))
                res_int = np.clip(res_int, -scale, scale - 1)
                # Convert to hex (2's complement for negative)
                if res_int < 0:
                    res_int += (1 << width)
            else:
                scale = 2**out_frac_bits
                res_int = int(np.round(res_float * scale))
                res_int = np.clip(res_int, 0, scale - 1)

            f.write(f"{res_int:02x}\n")

if __name__ == "__main__":
    os.makedirs("rtl/data", exist_ok=True)
    # Sigmoid: Input Q3.5 (signed), Output Q0.8 (unsigned)
    # Input range -4 to 4.
    gen_lut(sigmoid, "rtl/data/sigmoid.hex", width=8, frac_bits=5, out_frac_bits=8, signed_out=False)

    # Tanh: Input Q3.5 (signed), Output Q1.7 (signed)
    gen_lut(tanh, "rtl/data/tanh.hex", width=8, frac_bits=5, out_frac_bits=7, signed_out=True)
