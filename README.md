# Device Noise Reshapes the Implicit Bias of Shot Noise in Quantum Neural Network Training

*Ugail H, Howard N (2026) Device noise reshapes the implicit bias of shot noise in quantum neural network training. Under Review.*

A quantum neural network is trained from measurement outcomes, so every quantity the optimiser sees is an average over a finite number of shots. Once the circuit fits its training labels this shot noise does not vanish, and the parameters keep moving among the solutions that fit the data equally well. **This repository holds the code and the archived results showing that, on a device whose noise does not depend on the circuit parameters, this slow motion is a diffusion along the solutions of the noisy device, and that device noise reshapes the implicit bias of shot noise rather than merely blurring it.** The drift of the diffusion lowers the trace of the readout Fisher information, the readout shots set only its clock, and the gradient shots add a diffusion and a drift of their own that can locally point the other way.

<img width="2861" height="1407" alt="Figure9" src="https://github.com/user-attachments/assets/0384f4bd-8547-46be-a3bf-3935bda26a84" />


## What does this show?

The setting is a data re-uploading circuit with a single Pauli-string readout, a squared loss with inverse-variance weights, and stochastic gradient descent with one training example per step, N readout shots and M shots for every parameter-shift circuit. The two-qubit circuit (10 parameters) is simulated on six device models: an ideal device, depolarising noise, an asymmetric readout error, amplitude damping, and two models built from the calibration data of IBM processors (FakeFez and FakeTorino). All results are from exact simulation in the Pauli transfer representation with sampled binomial shots.

1. **The form of the description is that of an ideal device, but its content is not.** Parameter-independent noise leaves the output a sinusoid in every parameter and a single shot still returns ±1. The device enters only through the output, its gradient and its non-oscillating parts, which move the solutions, lower the Fisher trace on them and change the drift. The description is stated as a formal limit and tested numerically, not proved.

2. **In an exactly solvable one-qubit model, a contraction of the output alone reverses the mean motion.** At a label of 0.85 with M = 2, the measured velocity is 0.0154 ± 0.0010 on the ideal device (predicted 0.0162) and −0.0051 ± 0.0008 under the contraction c = 0.9 (predicted −0.0046), with the label and both shot numbers unchanged. For a pure contraction the limiting diffusion still has its highest density at the minima of the Fisher trace, for every finite number of gradient shots.

3. **Training follows the prediction for its own device.** Over long runs, the mean readout Fisher trace in training differs from the prediction for the device by a root-mean-square of at most 0.047 (exact gradients) and 0.055 (finite M), in units of the fall of the Fisher trace along the Fisher flow of the device. With exact gradients the ideal prediction misses by 0.24 on FakeFez and 1.03 on FakeTorino.

4. **The drift of a noisy device is not a multiple of the ideal drift.** In short training bursts, the pooled slopes of the measured drift and covariance against the derived coefficients lie between 0.997 and 1.042. In all 15 combinations of noisy device and gradient shots, the measured drift lies closer to its own prediction than to any multiple of the ideal drift.

5. **The training shots measure the quantity the drift lowers.** Splitting the gradient shots into two halves gives an unbiased reading of a squared gradient norm that equals the readout Fisher trace on the solutions, at no cost in additional circuits. The excess of the ordinary squared estimate, multiplied by M, reads the trace of the matrix that carries the effect of the gradient shots.

Twelve criteria with their tolerances were fixed before the full simulations, and all twelve were met. Further analyses specified afterwards are marked as exploratory.

## Contents

- **`device_noise_fisher_flow_pipeline.ipynb`** is the full reproduction notebook. It contains the Pauli transfer simulator of the logical and calibration-based device models, the shot sampler, the routines that compute the limiting drift and covariance on a noisy device, the integrator of the limiting diffusion, and the maps onto the interpolation manifold. It runs the self-tests, the one-qubit model (Stage 1), the two-qubit circuit on the six device models (Stage 2), the local test of the coefficients, the exploratory analyses and the stress tests, and it renders the figures of the paper. Each training run and analysis is cached as its own unit, so an interrupted run resumes where it stopped.

- **`Results.zip`** is the archived paper run. Unzipped, it gives `Results/paper/` with every CSV table, the provenance record of every unit, Figures 1 to 9 of the paper in `figures/`, and `manifest.json`. The manifest records the configuration, the seeds, the package versions, the time taken by every phase, a SHA-256 hash of every table and figure and a hash of the executed code. The archive also holds:
  - `self_tests_tests.csv` and `self_tests_aer_shots.csv`, the outcomes of the self-tests of the simulator and of its cross-checks against Qiskit Aer.
  - `stage1_predictions.sha256`, `stage2_predictions.sha256` and `matched_predictions.sha256`, the hashes that fixed the prediction tables before the corresponding training runs started.
  - `verdicts.csv`, `stage1_verdicts.csv`, `stage2_verdicts.csv` and `local_verdicts.csv`, the twelve criteria C1 to C12 with their tolerances and outcomes.

  The files in `figures/` carry the numbering of the paper. Figures 3 and 5 were redrawn from the archived tables for layout, without new simulations, so their hashes differ from those recorded under the notebook's own figure names in the manifest.

## Reproducing the results

The notebook needs Python 3.10 or later with NumPy, SciPy, pandas, matplotlib and Qiskit (with Qiskit Aer and Qiskit IBM Runtime for the calibration-based device models). No GPU is needed. The archived run used Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, matplotlib 3.10.0, Qiskit 2.6.3, Qiskit Aer 0.18.4 and Qiskit IBM Runtime 0.52.1.

```
git clone https://github.com/ugail/qnn-device-noise-fisher-flow.git
cd qnn-device-noise-fisher-flow
pip install numpy==2.4.6 scipy==1.16.3 pandas==2.2.3 matplotlib==3.10.0 qiskit==2.6.3 qiskit-aer==0.18.4 qiskit-ibm-runtime==0.52.1 jupyter
jupyter notebook device_noise_fisher_flow_pipeline.ipynb
```

Two environment variables control a run:

- `PIPELINE_MODE` is `paper` (the default, the full study) or `smoke` (a short run that exercises every step at a reduced size in a few minutes, whose numbers carry no evidential weight).
- `PIPELINE_RESULTS_DIR` is the folder that receives the output (the default is `results`). The tables of a run are written to a subfolder named after the mode.

The first cell of the notebook mounts Google Drive, sets both variables and installs the pinned Qiskit releases for a Colab run. For a local run, skip that cell and set the variables in the shell.

To inspect or redraw the archived results without recomputing, unzip `Results.zip`, point `PIPELINE_RESULTS_DIR` at the unzipped `Results` folder and run in `paper` mode. The notebook then reuses every cached unit whose configuration matches. The phase timings recorded in the manifest of the archived run add up to about 5.4 hours of computing time.

## Who is this for?

- **Researchers in quantum machine learning** who want to know what finite-shot training does after a circuit has fitted its labels on a noisy device, and how much the device changes the solutions that training prefers.
- **Researchers in optimisation and implicit bias** who want a worked, reproducible example of a limiting diffusion on a manifold of minimisers in which the noise comes from the measurement and the manifold itself depends on the device.
- **Experimentalists** who want an observable for hardware: the split-shot reading of the Fisher trace comes from the gradient shots that training spends anyway.
- **Reviewers** who want to check the numbers of the paper against the archived tables.

## Citation

If you use this code or the archived results, please cite:

> Ugail H, Howard N (2026) Device noise reshapes the implicit bias of shot noise in quantum neural network training. Under Review.

## License

Released under the MIT License.
