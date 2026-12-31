import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases

/-!
Finite-dimensional formalization skeleton for the 256 micro-detail design discussion.

What is proved here:
1. A 2-pixel block downsampled by summing has a nontrivial kernel:
   distinct high-resolution inputs can produce the same low-resolution observation.
   (Aliasing / non-identifiability.)
2. A two-hypothesis Bayes-risk lower bound when both high-resolution hypotheses
   map to the same observation: no estimator of the observation can beat the
   conditional variance / squared distance bound.
3. A finite 2x upsample (duplication) followed by pair-sum is 2 times the input
   (equivalently, normalized pair-average is a left inverse of upsample), and
   sharp high-resolution patterns can collide after pair-sum downsampling.

What is NOT proved here (and cannot be proved as a universal Lean theorem):
- that a particular neural architecture/training run on real face data will
  produce perceptually better eyelashes/highlights;
- convergence/generalization of SGD/Adam on this nonconvex network;
- subjective image quality or hardware latency in milliseconds.

Those are empirical claims; see app/docs/STYLEGAN_AND_DETAIL_DESIGN.md section 9.
-/

namespace MicroDetail

/-! ### 1. Aliasing / multiple high-resolution preimages of one 256 observation -/

/-- Sum of a two-pixel high-resolution block (unnormalized 2x downsampling). -/
def downPair (x : Fin 2 → ℝ) : ℝ := x 0 + x 1

/-- Two distinct high-resolution blocks with the same low-resolution sum. -/
theorem downPair_not_injective :
    ∃ x y : Fin 2 → ℝ, x ≠ y ∧ downPair x = downPair y := by
  let x : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
  let y : Fin 2 → ℝ := fun i => if i = 0 then 0 else 1
  refine ⟨x, y, ?_, ?_⟩
  · intro h
    have h0 := congrFun h 0
    simp [x, y] at h0
  · simp [downPair, x, y]

/-- Adding a zero-sum high-frequency perturbation leaves the low-res observation unchanged. -/
theorem downPair_add_zero_sum (x : Fin 2 → ℝ) (t : ℝ) :
    downPair (fun i => x i + (if i = 0 then t else -t)) = downPair x := by
  simp [downPair]
  ring

/-- If the zero-sum perturbation is nonzero, the high-resolution input really changes. -/
theorem zero_sum_perturbation_distinct (x : Fin 2 → ℝ) {t : ℝ} (ht : t ≠ 0) :
    (fun i => x i + (if i = 0 then t else -t)) ≠ x := by
  intro h
  have h0 := congrFun h 0
  simp at h0
  exact ht h0

/-! ### 2. Two-hypothesis Bayes risk lower bound under an identical observation -/

/-- Total squared error for two equally likely high-res hypotheses h0, h1,
observed through the same low-resolution observation (estimator g : Unit → ℝ). -/
noncomputable def totalSqErr (h0 h1 : ℝ) (g : Unit → ℝ) : ℝ :=
  (g () - h0) ^ 2 + (g () - h1) ^ 2

/-- Twice the total squared error is bounded below by the squared separation
between the two indistinguishable high-resolution hypotheses. -/
theorem two_hypotheses_bayes_lower_bound (h0 h1 : ℝ) (g : Unit → ℝ) :
    (h0 - h1) ^ 2 ≤ 2 * totalSqErr h0 h1 g := by
  unfold totalSqErr
  nlinarith [sq_nonneg (2 * g () - h0 - h1)]

/-- Equivalently, average squared error >= (h0 - h1)^2 / 4. -/
theorem two_hypotheses_bayes_lower_bound_avg (h0 h1 : ℝ) (g : Unit → ℝ) :
    (h0 - h1) ^ 2 / 4 ≤ totalSqErr h0 h1 g / 2 := by
  have h := two_hypotheses_bayes_lower_bound h0 h1 g
  linarith

/-! ### 3. Finite 2x upsample / pair-sum downsampling (PixelShuffle toy model) -/

/-- Duplicate each of 2 low-res pixels twice to make 4 high-res pixels. -/
def up2 (x : Fin 2 → ℝ) : Fin 4 → ℝ :=
  fun i => if i = 0 ∨ i = 1 then x 0 else x 1

/-- Pair-sum downsampling from 4 pixels to 2 pixels. -/
def down4 (y : Fin 4 → ℝ) : Fin 2 → ℝ :=
  fun i => if i = 0 then y 0 + y 1 else y 2 + y 3

/-- Pair-sum downsampling after 2x duplication equals 2 times the input
(normalizing by /2 gives a left inverse). -/
theorem down4_up2 (x : Fin 2 → ℝ) :
    down4 (up2 x) = fun i => 2 * x i := by
  ext i
  fin_cases i <;> simp [down4, up2] <;> ring

/-- Two sharp checkerboard high-res patterns collapse to the same low-res observation. -/
theorem down4_not_injective :
    ∃ y1 y2 : Fin 4 → ℝ, y1 ≠ y2 ∧ down4 y1 = down4 y2 := by
  let y1 : Fin 4 → ℝ := fun i => if i.val = 0 ∨ i.val = 2 then 1 else 0
  let y2 : Fin 4 → ℝ := fun i => if i.val = 1 ∨ i.val = 3 then 1 else 0
  refine ⟨y1, y2, ?_, ?_⟩
  · intro h
    have h0 := congrFun h 0
    simp [y1, y2] at h0
  · ext i
    fin_cases i <;> simp (config := { decide := true }) [down4, y1, y2]

end MicroDetail
