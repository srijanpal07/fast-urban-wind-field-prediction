# Presentation script (about 13 to 14 minutes)

Written to match the deck in `EE5351_final_presentation.pptx`. About 1,900
words for the main slides: roughly 13 to 14 minutes at a relaxed speaking pace
(140 words a minute), and under 15 even with pauses.
If you run long, shorten slides 9 and 11 first.

Cumulative time: 0:25 · 1:55 · 2:55 · 3:50 · 4:50 · 5:50 · 6:35 · 7:30 · 8:15 · 8:55 · 9:35 · 10:15 · 11:10 · 11:50 · 12:45 · 13:20

## Main slides

### Slide 1 — Title (0:25)
I am Srijan. My project is on Faster Urban Wind Forcast for Drone navigation. The forecasts come from a
neural network from my research, and basically we are rebuilding GroupNorm computation currently done in one of th steps in the pipeline, turned out to be the biggest cost on the GPU as a parallel reduction tree for infernece at batch-size of 1.

### Slide 2 — Application: wind-aware drone flight in a city (1:30)

Lets say a drone has to fly from A to B through a city, following the streets. The wind between buildings can be really strong, and it changes a
lot from one street to the next. So as the drone flies, it measures the wind
along its path. That's the green line in picture two, drawn on top of the true wind field, which comes from a CFD simulation.

From just those few samples, the model predicts the wind over the whole area.
That is picture three on the right.

The planner then uses that prediction to pick a route that is safer and uses less energy. And every time the drone reaches a waypoint and has more samples, it predicts and replans again.

Now, every one of those updates is a full forecast usinga flow matching model: 20 members times 20 steps, which is 400 forward passes of the network. 

Each pass takes about 4.4 milliseconds on the GPU, or about 100 milliseconds on the CPU. 
And one whole update was 1.78 seconds on the GPU and 40 to 44 seconds on the CPU. So the faster the model runs, the faster the drone can replan its route.

### Slide 3 — One wind forecast = 400 U-Net calls at batch size 1 (1:00)
A bit more on the model. It's a flow-matching model, which is a kind of
generative model. One forecast draws 20 different members, so the spread between them tells us how uncertain we are. Each member takes 20 steps, and each step is one call to a U-Net with about 14 million parameters, on a 300 by 300 grid.

The strip at the middle shows what one member looks like: it starts as pure
noise, and every step cleans it up a little until you get the forecast at the end.

So that is 400 U-Net calls per forecast, and they all run at batch size one. For one forecast, each step depends on the one before it, and the members run one after another.

The GPU is already 25 times faster than the CPU, but the question is whether we can improve the inference time.

### Slide 4 — Profiling: GroupNorm is the largest cost on GPU (0:55)
Before changing anything, I profiled one U-Net call to see where the GPU time actually goes. The biggest item came out to be GroupNorm: about a third of the GPU time, 34 percent, spread over 26 calls. That is more than all the convolutions put together, for an operation that is basically just a mean and a variance.

All the numbers in this presnetaion are from this machine at the bottom: an RTX 5000 Ada with 100 SMs. For the per-kernel breakdown I used the PyTorch profiler. For whole forecasts I used a plain timer with a synchronize.

### Slide 5 — GroupNorm: normalize each group of channels (1:00)
What computation is GroupNorm actually doing - It splits the channels into groups. On the largest tensor in the model there are 64 channels in 8 groups, so each group is 8 channels of 300 by 300. That is 720,000 values per group.

For each group it computes two numbers, the mean and the variance. Then it rescales every value with this formula, using a scale and a shift per channel that were learned in training.

On the right is the simple sequential version, which is also what I used as my reference for testing. Passes one and two are reductions: you take 720,000 values and squash them into one number, and every addition has to wait for the one before it. 
Pass three is easy, because every value can be done on its own.
So the reductions are the hard part to parallelize, and that is where the time
goes.

### Slide 6 — What PyTorch does now, and what can be done better at batch 1 (1:00)
Here is what currently PyTorch does. It gives each sample-and-group pair one thread block.
At batch one with 8 groups, that's 8 blocks. So 8 of the 100 SMs are working, and the other 92 are just sitting idle. I measured it: on the largest tensor, 212 of the 247 microseconds, that is 86 percent, is this 8-block reduction.

Now, PyTorch is built for training, where the batch is 32 or more. Then one block per group already gives you hundreds of blocks, the GPU is full, and there is no need to merge results between blocks.

But at inference, our batch is one and the maps are big. So the idea is simple:
split each group across lots of blocks, and then merge their partial results.
On this GPU that is 600 blocks, so every SM will be utilised.

### Slide 7 — Reduction trees (0:45)
To split up the sum we use a reduction tree, like we saw in class. On the
left is the normal way: seven additions, each one waiting for the last. On the
right is the tree: still seven additions, but done in three steps, and
everything in a step runs at the same time. In general it's log n steps instead
of n, so 720,000 values only need about 20 levels.

The one thing a tree needs is an associative operation, like plus or max. For mean and variance, each partial result is three numbers: a count, a mean, and M2, the sum of squared differences from the mean. The variance is just M2 divided by the count.

### Slide 8 — Our kernel: split each group into chunks, two kernels (0:55)
So here's the design. Each group gets cut into chunks, one block per chunk. 
On the largest tensor that's 75 blocks per group, times 8 groups, 600 blocks. That's exactly one full wave on this GPU: every block runs at once and nobody waits.

In Kernel one: each block reduces its chunk down to one partial result, that
count, mean and M2.

Blocks cannot wait for each other inside a kernel, so the end of
the kernel works as the barrier.

Kernel two then takes a group's 75 partials and merges them, which is the last level of the tree. And then it normalizes the data. Each thread loads four neighbouring values at once, and a warp's loads land in one continuous stretch of memory, so the reads are coalesced.

### Slide 9 — Kernel 1: a three-level reduction tree (0:45)
Looking into kernel one, the tree has three levels. First, each thread walks
through its own values and keeps a running count, mean and M2, all in registers.
Then the 32 threads in a warp combine their results without shared memory. 

Then the 8 warp results get combined through shared memory, so we end up with one partial per block.

And the "plus" of the tree is this merge formula. It takes two partials and gives you one. It doesn't matter what order you merge them in, which is exactly what lets us do it as a tree.

### Slide 10 — Verification (0:40)
I checked correctness at three levels. First, a standalone test against the
sequential C version in double precision, on every shape in the model, including
nasty data with a big mean. 

Second, nine unit tests against PyTorch. 

And third, with the the real model, full forecasts on six held-out cases, scored against the CFD ground truth. 

The error was at way inside the limit. 
It's not bit-for-bit the same as PyTorch, because the tree
adds things in a different order, but the forecast is the same.

### Slide 11 — CPU vs GPU across data sizes (0:40)
This plot is time per GroupNorm call against data size. 

For small inputs the CPU actually wins, because every GPU call has a fixed cost. 

My kernel overtakes the best CPU version at around a
million elements. 

PyTorch's GPU kernel needs about four million, because with only 8 blocks it acts more like a handful of CPU cores.

### Slide 12 — Inside model: the reduction is 14× faster, GroupNorm 6.8× (0:40)
Inside the model, across its 11 different GroupNorm shapes, my kernel is 1.7 to
8.3 times faster per call, and the biggest wins are on the largest tensors, where
PyTorch was the most starved for blocks. 

If you look only at the reduction part, it goes about 14 times faster. 

And all of GroupNorm together, in GPU time, goes about 7 times faster.

### Slide 13 — A faster kernel alone barely helped (0:55)
With this new kernel, one U-Net call went from 4.3 to
4.1 milliseconds. That's only 5 percent. This was not significant.

It turned out the host was the problem. Every U-Net call launches about 550 small
kernels from Python, and just issuing those takes the CPU about 4 milliseconds.

My kernel cut the GPU's work to 2.8 milliseconds, so now the GPU finishes early
and waits for the CPU. It's idle about a third of the time.

The fix is a CUDA Graph. You record all 550 launches once, and then replay the
whole thing with a single call. With the CPU out of the way, one call takes 2.86
milliseconds.


### Slide 14 — End to end: forecasts 1.5× faster (0:40)
So, end to end, for one full forecast. PyTorch takes 1.76 seconds. 

The graph on its own gives PyTorch only 8 percent, because PyTorch's GPU was already busy. 

My kernel on its own gives about 5 percent. 

But putting them together and you get 1.17 seconds. 
That's 1.5 times faster than PyTorch on the GPU, and 38 times faster than the CPU. 


### Slide 15 — On the drone's onboard computer: an emulated Jetson Orin NX (0:55)
But a drone can only carry a small GPU like Jtson Orin NX. I do not have one at this point, so I tried to emulate it on this machine: I limited the GPU to 8 SMs at the Jetson's clock speed, locked the memory clock low, and limited the CPU to 8 slow cores. It's only an approximation, not a real Jetson.

On that setup PyTorch takes about 23 seconds per forecast, and our kernel makes it
about 1.1 times faster. 

This is not much improvement. With only 8 SMs, PyTorch's 8 blocks already cover the whole GPU, so GroupNorm is just 10 percent of the time. 

The GPU itself is the bottleneck now, so the CUDA Graph doesn't help either. 
And running it on the drone's CPU alone would take almost three minutes.


### Slide 16 — Conclusions and next steps (0:35)
So to wrap up: the reduction is 14 times faster, GroupNorm about 7 times, and
the whole forecast 1.5 times faster on the workstation, with the same
predictions. 

At batch one, a faster kernel only pays off once the launch overhead is gone.

Next, I would like to do more work inside each kernel, go after the convolutions
since they dominate on small GPUs, and test on a real Jetson.

Thank you.

## Backup slides (for questions only)

### Slide 17 — Backup slides
Just the index. Jump to one only if a question needs it.

### Slide 18 — B1 · PCIe copies
If someone asks about data transfer: if you include copying the data to the GPU
and back, a single GroupNorm never beats the CPU. Pinned memory helps, but the
copy alone costs more than the GroupNorm. In the model that doesn't matter,
because everything stays on the GPU for all 400 calls, so there are no copies in
the loop.

### Slide 19 — B2 · Bandwidth and L2
If someone asks about bandwidth: while the data fits in the 64 MB L2 cache,
repeated calls hit in cache and look faster than DRAM peak. Past that, ours runs
at 323 GB/s effective. It actually reads x twice, so the real traffic is about
485 GB/s, which is 84 percent of the 576 GB/s peak. PyTorch drops to around 94.

### Slide 20 — B3 · Grid size
If someone asks why 600 blocks: one SM here holds 1536 threads, so 6 blocks of
256. Times 100 SMs is 600, one full wave. I tried 1 to 16 blocks per SM: 2 to 6
are all within 3 percent, 8 is 5 percent slower because it leaves a half-empty
second wave, and 1 is 17 percent slower because there aren't enough loads in
flight. The code reads the limit from the device, so on a GPU with 2048 threads
per SM it picks 8.

### Slide 21 — B4 · Guidance path
If someone asks about guidance, rho = 0.5: then every call needs a gradient, so
it's a forward and a backward pass. The backward is PyTorch's own, using our
saved mean and variance, so the gradients match by construction. But autograd
can't be put in a CUDA Graph here, so the CPU launch problem stays, and the gain
is only 1.01 times. The research code now uses rho = 0 by default, which is the
case in the main talk.

### Slide 22 — B5 · Batching the members
If someone asks why the members don't run in parallel: they could, since the
members are independent, just not the steps. I measured it. All 20 in one batch
take 1.78 seconds, which is no faster than one at a time. Batching cuts the
number of calls, but not the actual work, and at batch one the GPU is already
busy 93 percent of each call. The best PyTorch setting was two at a time, 1.33
seconds, and our kernel one at a time still beats it at 1.20. At batch 20,
PyTorch already gets 160 blocks, so our gain there drops to 1.14 times.
