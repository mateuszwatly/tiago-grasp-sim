# TIAGo finger effort investigation · 18 December 2026

Training seed 810206 stopped after update 8. The comparison uses the original 14 cm vertical lift, one-second hold, 5 cm minimum target rise and opposing contact rule. The controller now disables finger position drives after closing, then commands 16 N per finger, subject to the model limits. There was no training during this investigation.

| Group in comparison.csv | Position hold | Effort hold | Source |
|---|---:|---:|---|
| fixed | 0/16 | 15/16 | Preferred actions from update 8, same fixed bowl, same proposals to within 0.1 micrometres |
| selection | 6/32 | 17/32 | Update 2 best.pt, matched selection scenes and choices |
| eval | 1/8 | 7/8 | Same model, matched rotating bowl scenes from update 2 |

The fixed group repeats one scene with different actor samples. It measures the controller change on that scene. The evaluation panels are small, and the selection set informed checkpoint choice. The comparison does not establish hardware reliability.

## Data

* Original rows live in ../procedural_rl_810206/updates/ in train_00008.json, selection_00002.json and eval_00002.json.
* Updates run_001 through run_026 cover the baseline and position-controlled variations. Run_027 and run_028 use direct effort. Runs 029 through 036 alternate position and direct effort on two rim poses. The command labels in those exploratory files contain candidate index, extra insertion (mm), jaw offset (mm), mass (g), friction, roll (rad), pitch (rad), and tool-axis offset (mm). The effort mode is identified here by run number.
* Runs 037 through 052 replay the 16 fixed actions under the updated controller. The selection and eval JSON files in updates use the updated controller. The live session loaded the change after startup, so effort_spec.json records the effective settings for these comparisons.
* In runs 002 through 036 the trace columns are phase, two finger positions (m), wrist XYZ, target XYZ, target WXYZ, simulation time, left and right force magnitudes (N), opposed contact and rise (m). Peak force alone can hide a lost pinch. Median lift force in comparison.csv treats nonopposing samples as zero.
