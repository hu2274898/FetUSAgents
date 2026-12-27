# Plane Multi question formatting

All 233 records in [vqa_plane_multi.json](vqa_plane_multi.json) have a nonempty
string in `question`. For each legacy object, the string consists of the
original stem, one space, and the top-level options joined with `, ` in A–D
order. The nested options matched the top-level options in every case.
Image IDs, record order, options and answer keys are unchanged.

| Snapshot | Strings | Objects | SHA-256 of the JSON file |
| --- | ---: | ---: | --- |
| Preprocessing backup (internal) | 214 | 19 | `58daf60713cbe47729446c01f8549b66e42fe409b580166dccbd4c3bda1781b3` |
| [Previous public file](https://github.com/hu2274898/FetUSAgents/blob/2a88550cf1701ee6ec8d0490cedae83afa250c6e/FetUS-VQA/vqa_plane_multi.json) | 231 | 2 | `7a26340383d1b3088ac6060d3875d46a669a6cf9cbe1b0e626d1aad5300d88ab` |
| Corrected file | 233 | 0 | `b6535b2166fd9254f426cfc1b93bac301c20c8f32770890ec7243064190e3cb9` |

The first cleanup converted 17 objects. The two remaining objects used
`question.question` for the stem. This release converts both.

| Change | Original stem field | Image IDs |
| --- | --- | --- |
| First cleanup (14) | `question.text` | `patient012_DZA_plane1`, `patient014_DZA_plane3`, `patient045_DZA_plane1`, `patient005_EGY_plane1`, `patient009_EGY_plane1`, `patient011_EGY_plane0`, `patient014_EGY_plane0`, `patient014_EGY_plane2`, `patient015_EGY_plane3`, `patient015_EGY_plane2`, `patient024_EGY_plane2`, `patient007_MWI_plane3`, `patient006_GHA_plane0`, `patient042_GHA_plane0` |
| First cleanup (3) | `question.query` | `patient004_DZA_plane2`, `patient031_UGA_plane1`, `patient028_GHA_plane0` |
| This release (2) | `question.question` | `patient048_DZA_plane3`, `patient022_UGA_plane2` |

These counts track changes in JSON representation only. They do not
document a separate review of clinical content or a rerun of model evaluations.
