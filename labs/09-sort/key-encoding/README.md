# Key encoding for radix sort

Map floats, signed ints, descending orders, multi-field orders and fp16 to unsigned bits whose order is the desired order, so radix sort applies.

Program: `srt_key_encoding_optimized` (file `srt_key_encoding_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_key_encoding_optimized.cu -o srt_key_encoding_optimized
./srt_key_encoding_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Merge sort with operator<

- **Definition:** Comparison sort on floats.
- **Idea:** No encoding.
- **What it does:** CUB merge sort.
- **Advantages:** General.
- **Disadvantages:** O(N log N).
- **Use when:** Arbitrary comparators.

### 2. Manual encode + radix + decode

- **Definition:** Negative -> flip all bits, positive -> flip sign bit.
- **Idea:** Order-preserving bijection.
- **What it does:** 2 extra passes.
- **Advantages:** Any fixed-width type.
- **Disadvantages:** Encode/decode passes.
- **Use when:** Custom key types.

### 3. CUB radix on float

- **Definition:** CUB applies the trick internally.
- **Idea:** Built-in.
- **What it does:** 4 passes.
- **Advantages:** Fastest, simplest.
- **Disadvantages:** —
- **Use when:** Default for floats/ints.

### 4a/4b. Descending

- **Definition:** SortKeysDescending vs ~enc(x).
- **Idea:** Invert bits to reverse order.
- **What it does:** Same pass count.
- **Advantages:** Mixed asc/desc fields possible.
- **Disadvantages:** —
- **Use when:** Descending fields.

### 5a. Lexicographic merge sort

- **Definition:** Struct comparator (cat asc, score desc, idx).
- **Idea:** General.
- **What it does:** Comparison sort.
- **Advantages:** No packing.
- **Disadvantages:** Slower.
- **Use when:** Complex orders.

### 5b. 64-bit composite key

- **Definition:** cat << 32 | ~enc(score), radix on 36 bits + index.
- **Idea:** Concatenate encoded fields.
- **What it does:** 5 passes + gather.
- **Advantages:** Fast multi-field sort.
- **Disadvantages:** Fields must fit 64 bits.
- **Use when:** Default multi-field.

### 6. fp16 keys

- **Definition:** 16-bit encoding, 2 passes.
- **Idea:** Narrow keys = fewer passes.
- **What it does:** Encode + radix.
- **Advantages:** Half the passes of fp32.
- **Disadvantages:** —
- **Use when:** Logits / scores in fp16.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
