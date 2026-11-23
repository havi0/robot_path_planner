# Decision explanations ("Why this action?")

Live Simulation shows, for every decision of the DQN controllers, why the network chose
its action. Implementation: `navigation/explain.py`; shown in the Live Simulation side
panel, as orange beams in the 3D view and on the Overview LiDAR radar.

## Method: occlusion analysis

For the observation the policy actually used, the network is re-run in one batched
forward pass with single inputs replaced by a neutral value:

* each of the 24 LiDAR beams set to "clear" (maximum range)
* the goal direction set to "straight ahead"
* the previous command set to "stopped"

**Importance** of an input is how much the chosen action's lead over the runner-up
(its Q-value margin) drops when that input is neutralised. If the best action changes,
the explanation reports that this input **alone flips the choice**, and to which action.

## What it is and isn't

* It explains the **network's** preference. When the recovery behaviour is driving
  (robot stuck), the panel says so. The safety layer can still override the action.
* Inputs are removed one at a time, so interactions between inputs are not captured.
  It's a local, approximate explanation, not a proof of the network's reasoning.
* Planners (A*, Dijkstra) follow a computed path, so there's nothing to explain. Q-learning is not covered.
* Explanations are computed live and are not stored in episode recordings.

## Tests

`tests/test_explain.py` checks that:

* the explained choice equals the network's real argmax
* every "would choose X instead" claim reproduces when that beam is actually cleared
* recovery-driven steps are labelled as such
