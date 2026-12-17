# Locked evaluation of the selected method

This test is independent of the [64-source selection set](protocol.md). Acquisition starts only after its operating point and thresholds have been recorded. Keep the Python issuer interface, key derivation, readout and all thresholds fixed for evaluation. Execute the selected arm alone. There is no further choice of profile based on these results.

## Population and unit of analysis

The [manifest](holdout.json) contains the next 128 disjoint MS COCO train2017 captions, beginning at zero-based position 762 of the filtered stream. Use the first 32 as issuance prompts and the next three blocks of 32 as replacements, in order. Check both caption hashes and source IDs against the pilot and selection sets.

Use eight new keys with four issuance prompts per key. Each issuance receives all 17 conditions from the comparison. Report clean verification out of 32, nine benign edits out of 288, regeneration out of 32 and two surrogate models by three prompts out of 192. Report the number of affected sources out of 32 and each key's rate. Keep unreadable signs in every denominator. Each score interval is evaluated only where the correct blind index and a finite score are available.

The primary adverse outcome is at least one accepted Reprompt per source. A clear forgery call, abstention and unreadable sign have distinct meanings. Show all of them. Report how many forgeries reached each consistency gate. Show the full transfer, endpoint, residual, Gram and random projection controls with the initial 24-source benign calibration. No selecting projections or fitting thresholds to this evaluation.

## Negative controls

Use a wrong trial key for each clean release and record the sign match event. Separately run complete verification on [900 fresh MS COCO val2017 images](natural900.json), grouped by nine independent keys. These photos occupy positions 200 through 1099 in the sorted archive of 2,000 reference filenames. Each photo is verified against the official file bytes before use. Archived pilot photos are disjoint. Report natural decisions out of 900, keeping the 100 pilot photos separate because the selected carrier can differ. These checks concern unrelated photos and mismatched research keys under this fixed pipeline. They do not certify rare event rates or adversarial security.
