# No-training version: results

**Read `RULES.md` first.** The formula was fixed after the runs had finished but before the results were opened, so this is
weaker evidence than the pre-registered main test in `../RESULTS.md`.

- Against IIMM: **PASS**.
- Against IIMM given the same extra information: **NOT SHOWN**.
- Which encoder forgets more, against always saying vision: **NOT SHOWN**.

Output of `python score.py score ../results` (errors in points; the last column is the average forgetting):

```
== all 288 runs (the verdict)
  error ours: 10.58
  error iimm: 16.06
  error iimm_info: 11.54
  vs iimm: gain 5.48 (2.67 to 8.77), lowest with one dataset removed 4.26: PASS
  vs iimm_info: gain 0.96 (-0.85 to 2.66), lowest with one dataset removed 0.62: NOT SHOWN
  encoder: right 0.937, always vision 0.860, n 221; gain 7.69 (-1.32 to 23.37), lowest with one dataset removed 3.98: NOT SHOWN
== 252 runs without MNIST/Imagenette
  error ours: 10.25
  error iimm: 15.53
  error iimm_info: 11.36
  vs iimm: gain 5.28 (2.17 to 8.93), lowest with one dataset removed 3.94: PASS
  vs iimm_info: gain 1.11 (-0.87 to 2.91), lowest with one dataset removed 0.73: NOT SHOWN
  encoder: right 0.932, always vision 0.853, n 191; gain 7.85 (-2.21 to 24.85), lowest with one dataset removed 4.05: NOT SHOWN
                ours   iimm  iimm_info  total
new                                          
CUB200          9.37  13.40      11.82  40.48
Caltech101     12.84  17.91      15.61  38.21
DermaMNIST     17.35  23.20      16.29  47.77
EMNISTLetters   7.36  11.50       9.69  60.91
FER2013        11.89  27.09       9.23  46.31
OrganAMNIST     7.49  12.15       8.84  64.00
PathMNIST       9.58  12.39      10.44  64.56
RESISC45        8.74  14.75      10.45  56.17
StanfordCars   10.59  12.10      11.47  38.46
```
