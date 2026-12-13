# Adding a deeper level

A level moves the boundary one decision earlier: one more step, or one more part of a step, is computed as
probabilities instead of drawn. The first four levels were built in this order, and the way below is theirs.
`stage5` and `stage6` integrate decisions in front of the boundary by worlds ([](../how-it-works/worlds.md)); a level
of that kind supplies the same evidence in its own form: a second computation of the same sums in another grouping
(its passes), point weights that must give the level inside the worlds, and a check of what it assumes about the
model on the run's own data.

## What a level has to supply

For the decision it adds, the level needs, for every chooser:

- **the alternatives and their probabilities**, as the step computes them, evaluated on the state at the boundary
  (`expect.front`); and
- **what each alternative changes behind it**: which utilities of the later steps read the decision, so that they
  can be evaluated again for every alternative (`expect.base` has the functions that evaluate a later step on
  synthetic rows: any trip at any origin, destination or departure).

The expected tables are then a sum over the alternatives, weighted by their probabilities, of the tables of the
level before (`expect.laststop` does this for the last stop of a leg and is the model to follow).

## The discipline

1. **Write the reference first.** Extend `expect.replay`, which works on a complete simulation's states. There
   every probability can be compared with the step that drew from it, bit for bit. A level whose probabilities are
   not the step's own is wrong, however plausible its matrices look.
2. **Add the degenerate check.** With the new decision replaced by a point mass on the value drawn, the new
   level must give the tables of the level before, bit for bit.
3. **Add controls.** Deliberately wrong variants (a dependency left out, a term held at its drawn value) that the
   checks must reject. `MUTATIONS` in `expect.laststop` lists the ones of stage3.
4. **Then the one-pass form.** `expect.front` evaluates the same surfaces on a run that stopped at the boundary,
   and `verification.boundary` shows that its tables are the reference's and read nothing a later step would have
   drawn.
5. **State the assumptions and check them.** If the level relies on a model's structure (stage3 relies on the one
   way the trip scheduling specification reads a tour's stops), `expect.support` has to refuse a model that does
   not have it, before the run starts.

Exactness is the standard: the level is a conditional expectation computed without sampling and without
approximation, and verification compares it as an identity. A level that needs an approximation is a different
kind of feature and should say so in its name.
