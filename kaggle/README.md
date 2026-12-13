# Kaggle late submission

The competition is a code competition: the hidden test images only exist inside a Kaggle notebook,
which must run with internet off. Our pipeline is in `src/` and the two small models are in `models/`;
`submission_kernel.py` only connects them to the Kaggle paths.

## Steps (Kaggle API, from the repository root)

1. Upload the code as a private Kaggle dataset (`group43-ceng313-code`):
   ```
   mkdir -p kaggle_push/code && cp -r src models kaggle_push/code/
   cp kaggle/dataset-metadata.json kaggle_push/code/
   kaggle datasets create -p kaggle_push/code --dir-mode zip      # later: kaggle datasets version -p ... -m "update"
   ```
2. Push the notebook (it attaches the competition data and the dataset above):
   ```
   mkdir -p kaggle_push/kernel && cp kaggle/submission_kernel.py kaggle/kernel-metadata.json kaggle_push/kernel/
   kaggle kernels push -p kaggle_push/kernel
   ```
3. When the run has finished, open the notebook on Kaggle, *Submit to competition*
   (late submission), and save a screenshot of the score in `submissions/`.

Replace `USERNAME` in both metadata files with the Kaggle user name first. `kaggle_push/` is git-ignored.

## Dry run before submitting

`assignment2_solution.ipynb` (section 8) runs this script on three validation images saved as a fake test set,
by setting `ECG_COMP_DIR` (folder with `test.csv` and `test/<id>.png`), `ECG_CODE_DIR` (repository root) and
`ECG_OUT` (output file), and scores the result with the official metric.
