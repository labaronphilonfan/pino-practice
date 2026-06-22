https://arxiv.org/pdf/2010.08895

https://arxiv.org/pdf/2111.03794

Read through these two papers in preparation for next meeting.
Built FNO surrogate on Darcy benchmark.
Loaded dataset thru neuralop's loader, and set up training loop.
Trained for 20 epochs with batch size 32.
Evaluated relative L2 error as defined in paper on test-data at resolution 16 and 32.
--> got near equal error on resolution 16 & 32's L2 errors, which indicated FNO's resolution invariance as discussed in paper
But, our absolute errors were still ~22% compared to the paper's ~1-2%, meaning we need to increase # of epochs to get convergence in L2 loss.


