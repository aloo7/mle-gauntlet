# evl_calibration: calibration error and bounded temperature fitting

Camp: evaluation. Difficulty: hard. Estimated expert time: 50 minutes.

Implement these functions in `solution.py` using NumPy and the standard library.

```python
def ece(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15, *,
        binning: str = "width", classwise: bool = False) -> float
def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float
```

Inputs are float32 or float64 matrices with examples on rows and classes on columns, and an integer label array with one zero-based class index per row. Both dimensions may be one. Outputs are real numbers.

* **R1 (calibration error).** For top-label ECE, use the maximum probability per row as confidence and whether the predicted class equals the label as target (1 or 0). Break argmax ties in favor of the lowest class index. ECE is the sum, over bins, of the absolute sum of target minus confidence divided by the total number of examples. Empty bins contribute zero. ECE must match within absolute error 1e-12.
* **R2 (width).** With b bins, use internal edges `j / b` for j from 1 to b-1, rounded to float64. A confidence equal to an edge goes in the bin below it. Zero goes in the first bin and one in the last bin.
* **R3 (mass).** For `binning="mass"`, sort by numerical confidence and keep each whole group of equal confidences together. If the tied group spans zero-based sorted positions s through e-1, place every member in bin `floor(b * (s + e) / (2*N))`. This can leave bins empty. Row order has no effect.
* **R4 (classwise).** Compute one ECE per class from that column and the indicator that the label equals that class. Recompute the bins for each class and average the errors giving every class equal weight, including classes never predicted or never labeled.
* **R5 (temperature).** Minimize mean negative log-likelihood of the true class after softmax of logits divided by T over `0.05 <= T <= 20.0`. Logits can have magnitudes up to 1e6, and computations must be finite under NumPy error settings that raise on overflow, division by zero, or invalid arithmetic. For an interior optimum, T must match within relative error 2e-6 plus absolute error 3e-8, and the absolute derivative of mean NLL with respect to inverse temperature at the result must be at most 2e-7 when mean row span is at most 10. The fitted NLL must be no greater than NLL at T=1, allowing absolute error 2e-10. The same NLL tolerance applies when comparing to a dense grid search over the stated interval. If the constrained minimum is at either boundary, return that boundary exactly. If every row is constant across columns, return exactly 1.0.
* **R6 (equivariance).** Adding a constant to every entry of any row must leave the fit unchanged when the differences are preserved exactly. Multiplying all logits by a positive factor multiplies the fitted temperature by the same factor whenever both optima are interior. Use the R5 temperature tolerance.
* **R7 (validation).** Raise ValueError for empty matrices, incorrect matrix or label dimensions, mismatched label length, out-of-range labels, or nonfinite matrix entries. ECE also raises ValueError for probabilities outside [0,1], row sums differing from one by more than 1e-6, nonpositive integer bin counts, or an unknown binning name. Temperature fitting also raises ValueError for logits of magnitude greater than 1e6.
