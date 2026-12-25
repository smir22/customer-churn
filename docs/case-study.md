# Case study: customer churn, from training to drift detection

## The problem

A telecom provider wants to know which customers are likely to leave while there is still time to act. The [dataset](https://doi.org/10.24432/C5JW3Z) covers nine months of customer activity and records who had left by the end of month 12. It has 3,150 customers, and 15.7% of them left.

The model is the small part of this project. The real question was what it takes to run one properly: knowing which data and settings produced a model, controlling which version goes live, replacing it without a rebuild, and noticing when customer behaviour changes.

## My decisions

### Keep repeated rows, for now

The data has 300 exact repeated rows and no customer ID. At first I couldn't tell whether they were duplicates or different customers with the same values, so I kept them. To stop them inflating the scores, customers with identical inputs always stay on the same side of the train/test split and of each cross-validation fold. That turned out not to be enough, as [the result](#the-result) explains.

### Put account status back in

Account status was first left out in case it gave away the answer. I questioned that, because the numbers showed it isn't the same thing as churn: 412 inactive customers stayed and 125 active customers left. The dataset's documentation also says it was recorded before the outcome. Adding it back cut the customer profiles with conflicting outcomes from 22 to 14.

### Promote only a better model

At first, the newest best run would have been registered without being compared with the live model. I changed the rule so a model goes live only if its mean cross-validation F1 beats the current one. That comparison happens before anything is registered, so a run that doesn't improve leaves the registry untouched.

### Change models without restarting

The API loads whichever version holds the `production` alias. I asked for two additions: a readiness check that makes a real prediction, and a `/reload` endpoint that picks up a newly promoted model. If the new model fails, the API keeps using the old one.

### Record which data was used

A model's settings aren't enough to reproduce it, so each run also records a hash of the dataset, the split seed and the package versions. Drift reports go to a separate MLflow experiment, because they don't share metrics with training runs and would otherwise be overwritten by the next check.

## The trade-offs

| I chose | Over | What it costs |
| --- | --- | --- |
| Highest cross-validation F1 (200 trees, 0.860) | A smaller model that scored nearly as well (50 trees, 0.850) | Four times as many trees for a gain of about 0.01. The 50-tree model even did slightly better on the test set, but choosing by test score would make that score unreliable. In production I'd set a rule to prefer the cheaper model when scores are close. |
| Simulated drift: call time tripled, texts cut to about a quarter | Waiting for real customer data | It proves the check works, but says nothing about real customers. |
| Flagging drift when 10% of features change | Evidently's default of 50% | It catches a two-feature change that the default misses, but gives false alarms on small batches: 19 of 40 unshifted samples of 200 rows, compared with 1 of 40 at 500 rows. |
| Docker Compose on one machine | Kubernetes in the cloud | It's easy to run from a fresh clone, but has no replicas, gradual rollout or automatic recovery from a failed health check. |
| Finishing the full loop first | Adding automated tests and CI | Changes are checked by hand for now. This is the first gap I'd close. |

## The result

The platform works end to end: one command takes a fresh clone to a running API.

The live model scores an F1 of 0.818 on the held-out rows, with a precision of 0.833 and a recall of 0.803. **That score is too optimistic for new customers.** A later check found that the file looks like about 50 base customers, each repeated roughly 63 times with small changes. Rows 0, 50 and 100, for example, have 4,370, 4,430 and 4,310 seconds of calls. The split keeps identical rows together but not these near-copies, so the model is tested on customers very similar to ones it trained on.

| How rows are kept together in cross-validation | Average F1 (200 trees) |
| --- | --- |
| Identical rows only, as in this project | 0.85 |
| Every version of the same base customer | 0.41 |

The second figure is rough, because it rests on only 50 groups. It's still the fairer guide to how the model would do on customers it has never seen.

When I applied the simulated drift to the held-out rows, F1 fell from 0.82 to 0.68, which shows why the drift check matters.

## What I learned

**Question the data before trusting the score.** I first kept the repeated rows because they could technically have been different people. I now think they are duplicates and should be removed. It's very unlikely that two customers have the same age, the same call time to the second and the same number of texts.

**How MLflow fits together.** An experiment is a logical group of runs, and a run is one individual training attempt. A logged model is tied to the run that made it. A registered model is the one we manage for release, and in this project a new version only goes live if it beats the current champion. Each run trains six models but saves only one: the main model, trained on the whole training set. The other five are cross-validation models, used to get an average score.

**Do the check before the work.** My first `register.py` found the best run, registered its model, compared it with the live one, and only then decided whether to promote it. Registering first was unnecessary. You can compare the best run with the live model straight away and only register it if it's better, which removes a step.

**What I'd add next.** Tests with pytest, an Airflow DAG and Prometheus monitoring. I'd also improve the comments and readability, and write some runbooks.
