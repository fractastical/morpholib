import Std
namespace FourLights
-- A unary-input deterministic Moore machine, observed before each tick.
structure Lamp (n : Nat) where
  start : Fin (n+1)
  tick : Fin (n+1) → Fin (n+1)
  emit : Fin (n+1) → Bool

def state {n : Nat} (m : Lamp n) : Nat → Fin (n+1)
  | 0 => m.start
  | t+1 => m.tick (state m t)

def replay {n : Nat} (x : Fin n → Bool) (tail : Bool) : Lamp n where
  start := ⟨0,by omega⟩
  tick i := ⟨min (i.val+1) n,by omega⟩
  emit i := if h : i.val < n then x ⟨i.val,h⟩ else tail

theorem clock {n : Nat} (x : Fin n → Bool) (b : Bool) (t : Nat) (h : t ≤ n) :
    (state (replay x b) t).val = t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    change min ((state (replay x b) t).val+1) n = t+1
    rw [ih (by omega), Nat.min_eq_left h]

def trace {n : Nat} (m : Lamp n) (t : Nat) := m.emit (state m t)

theorem replayPrefix {n : Nat} (x : Fin n → Bool) (b : Bool) (i : Fin n) :
    trace (replay x b) i.val = x i := by
  unfold trace
  change (if h : (state (replay x b) i.val).val < n then x ⟨_,h⟩ else b) = _
  simp [clock x b i.val (Nat.le_of_lt i.isLt), i.isLt]

theorem finiteReplay (n : Nat) (x : Fin n → Bool) :
    ∃ m : Lamp n, ∀ i : Fin n, trace m i.val = x i :=
  ⟨replay x false, replayPrefix x false⟩

theorem unknownNext (n : Nat) (x : Fin n → Bool) :
    ∃ a b : Lamp n, (∀ i : Fin n, trace a i.val = x i ∧ trace b i.val = x i) ∧
      trace a n ≠ trace b n := by
  refine ⟨replay x false, replay x true, fun i => ⟨replayPrefix x false i,replayPrefix x true i⟩, ?_⟩
  have endBit (b : Bool) : trace (replay x b) n = b := by
    unfold trace
    change (if h : (state (replay x b) n).val < n then x ⟨_,h⟩ else b) = _
    simp [clock x b n (Nat.le_refl n)]
  rw [endBit,endBit]; decide
#print axioms finiteReplay
#print axioms unknownNext
end FourLights
