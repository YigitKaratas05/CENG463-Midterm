"""Build LaTeX from saved evidence; does not train, select or evaluate models."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; T=ROOT/'results/tables'; OUT=ROOT/'report'
S=json.loads((ROOT/'results/summary.json').read_text())
def read(n): return pd.read_csv(T/(n+'.csv'))
def esc(s):
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','→':r'$\to$','≤':r'$\leq$'}
    return ''.join(replacements.get(c,c) for c in str(s))
def fmt(v):
    if isinstance(v,(float,np.floating)): return f'{v:.4f}'
    return esc(v)
def table(d,caption,cols=None):
    if cols is not None: d=d[cols]
    rows=[' & '.join(esc(c) for c in d.columns)+r' \\ \midrule']
    rows+=[' & '.join(fmt(v) for v in row)+r' \\' for row in d.itertuples(index=False,name=None)]
    return '\n'+r'\begin{table}[H]\centering\small'+'\n'+r'\caption{'+caption+'}\n'+r'\begin{adjustbox}{max width=\textwidth}\begin{tabular}{'+'l'*len(d.columns)+'}\n'+r'\toprule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}\end{adjustbox}\end{table}'+'\n'
def paragraphs(rows,caption,widths):
    # Longtable naturally wraps narrative cells and can continue over pages.
    spec=''.join('p{'+str(w)+r'\textwidth}' for w in widths)
    out=r'\begin{longtable}{'+spec+'}\n'+r'\caption{'+caption+r'}\\\toprule'+'\n'
    for i,row in enumerate(rows):
        out+=' & '.join(esc(v) for v in row)+r' \\'+'\n'
        if i==0: out+=r'\midrule\endfirsthead\toprule'+'\n'+' & '.join(esc(v) for v in row)+r' \\\midrule\endhead'+'\n'
    return out+r'\bottomrule\end{longtable}'+'\n'
def figure(name,caption,width='.94'):
    return '\n'+r'\begin{figure}[H]\centering\includegraphics[width='+width+r'\textwidth]{../results/figures/'+name+'.png}'+r'\caption{'+caption+r'}\end{figure}'+'\n'
def section(n,title): return '\n'+r'\clearpage\section{'+title+'}\n'
def sub(t): return '\n'+r'\subsection{'+t+'}\n'
v=read('classification_validation'); test=read('classification_test'); rv=read('regression_validation'); rt=read('regression_test')
tex=r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,headheight=14pt]{geometry}
\usepackage{fontspec}
\setmainfont{lmroman10-regular.otf}[BoldFont=lmroman10-bold.otf,ItalicFont=lmroman10-italic.otf,BoldItalicFont=lmroman10-bolditalic.otf]
\usepackage{graphicx,booktabs,longtable,array,amsmath,float,adjustbox,fancyhdr}
\usepackage[hidelinks]{hyperref}
\pagestyle{fancy}\fancyhf{}\lhead{CENG 463 -- Midterm}\rhead{Yiğit Karataş | 330201099}\cfoot{\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}\setlength{\emergencystretch}{3em}
\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.08}
\setlength{\textfloatsep}{8pt}\setlength{\intextsep}{8pt}
\hypersetup{pdftitle={CENG 463 Midterm - Short Report},pdfauthor={Yigit Karatas}}
\begin{document}\fontsize{10}{12}\selectfont
\begin{center}
{\Large\bfseries CENG 463 -- Machine Learning}\par
{\large Take-Home Midterm}\par
Yiğit Karataş -- 330201099\par
November 3, 2026
\end{center}
\textbf{Repository:} Add your actual GitHub/Colab URL before submission.
\section{Introduction, research questions, and datasets}
This study compares basic machine-learning models. The main questions are: which models work well, how leakage changes a score, and whether a good model stays useful when inputs become noisy.

For classification, I use the scikit-learn digits dataset: 1,797 handwritten images, ten classes, and 64 numeric pixels per image. Values range from 0 to 16 [1]. This is the packaged subset, not the full UCI dataset. For regression, I use diabetes: 442 patients, ten baseline variables, and a continuous one-year progression score [2]. Error units are dataset score units, not a stated clinical unit.
\section{Data audit, preprocessing, and leakage controls}
'''
tex+=table(read('audit')[['dataset','rows','features','missing','duplicate_predictor_rows','constant_features_train']].rename(columns={'duplicate_predictor_rows':'Duplicates','constant_features_train':'Constant train features'}),'Basic data audit.')
tex+=r'''There are no missing values or duplicate input rows. Digits has three constant training pixels. They remain in the data, but may hurt NB under noise. Inputs contain no row IDs or outcome-derived columns. In diabetes, sex is already a binary numeric code. Training correlations are strong for s1/s2 (0.895) and s3/s4 (-0.731). IQR checks flag unusual values, especially in s4; I keep them because a flag alone does not prove an error.

The split seed is 463. Digits uses stratified train/validation/test sets of 1,077/360/360 rows; diabetes uses random sets of 264/89/89. Saved indices are disjoint. In 100 seed comparisons, the mean maximum test class-share deviation is 2.642 percentage points for random sampling and 0.150 for stratification. Stratification helps class balance, but cannot fix writer overlap or time dependence. Random sampling may miss rare classes; group/time splits are needed for dependent data.

Each model has a training-only median imputer. Logistic, k-NN, NB and linear regressors use training-fitted scaling; trees need no scaling. NB compares min--max and standard scaling. These datasets need no learned text vocabulary. The code also includes a mixed-data helper with one-hot encoding and unknown-category handling. All fitted preprocessing stays inside CV pipelines [3].

\textbf{Leakage example:} a valid logistic model gets validation F1 = 0.9862. An explicitly \textbf{INVALID} tree given the true digit as an extra input gets 1.0000. The answer would not be available at prediction time, so this is not a useful improvement. The models also differ, so this is an illustration, not an isolated causal estimate. It is excluded from every final comparison.

Three common failures are fitting preprocessing before splitting, tuning on test scores, and allowing related rows into different partitions. The fixed split and pipelines prevent the first two; missing writer IDs remain a limitation.
'''
tex+=figure('protocol','Workflow: preprocessing and tuning use training only; test comes last.','.84')
tex+=r'''\clearpage
\section{Methods and experimental design (Questions 1--5)}
The classification models are a majority-class dummy, Logistic Regression, Gaussian Naive Bayes (NB), k-NN, Decision Tree, Random Forest, AdaBoost and Gradient Boosting. Gaussian NB accepts numeric pixels, but its independent-pixel assumption is weak. Scaling helps distance-based k-NN and the regularized logistic model. The strongest Q2 non-tree reference is k-NN, chosen by training CV.

For regression, I fit a mean dummy, OLS, Ridge, Lasso and Random Forest. Ridge shrinks coefficients with an L2 penalty. Lasso uses an L1 penalty and can make coefficients zero. A separate tree-depth sweep shows underfitting and overfitting.

Forest averages bootstrapped trees; random feature choices reduce tree correlation. Boosting builds models sequentially to correct earlier errors. AdaBoost uses default stumps; Gradient Boosting uses depth-two trees. A depth-three tree is drawn separately for explanation.
\section{Validation scheme, tuning grids, seeds, and environment}
All classification models use the same three stratified training folds and Macro-F1 selection. Regression uses the same three shuffled training folds and minimum RMSE. Seed 463 is fixed. Each winning model is fitted on training only. Validation is used for error analysis, robustness and selection; it is not added to training. Test evaluation happens once after the decisions are saved. CV scores reused for tuning may be optimistic.
'''
g=json.loads((ROOT/'results/search_spaces.json').read_text())
rows=[['Model','Compared settings']]
for n,space in g.items():
 if n=='Dummy': continue
 rows.append([n,'; '.join(k.replace('model__','')+': '+', '.join(vals) for k,vals in space.items())])
tex+=paragraphs(rows,'Classification search grids. Unlisted settings use scikit-learn 1.7.2 defaults.',[.17,.76])
tex+=r'''Regression searches: Ridge alpha = \{.001, .01, .1, 1, 10, 100\}; Lasso alpha = \{.001, .01, .1, 1, 10, 30\}. The 150-tree regressor compares depths 3, 6 and unrestricted, and leaf sizes 2 and 8. Diagnostic tree depths are 1, 2, 3, 4, 6, 10 and unrestricted.

\textbf{Environment:} Python 3.12.14, scikit-learn 1.7.2, NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3 and matplotlib 3.10.7. Execution used macOS on ARM, 11 visible logical CPUs and one computation thread. Exact chip/RAM information was unavailable. The experiment took about 21 seconds, excluding setup and report generation. Full grids, fold results, settings and environment details are saved with the code.
'''
tex+=r'''\clearpage\section{Results and interpretation}
\subsection*{Classification (Q2 and Q4)}
'''
tex+=table(v[['model','cv_mean','cv_sd','accuracy','macro_f1','fit_seconds','inference_us_per_row']].rename(columns={'cv_mean':'CV F1','cv_sd':'SD','accuracy':'Val Acc.','macro_f1':'Val F1','fit_seconds':'Fit s','inference_us_per_row':'Predict us/row'}),'Classification results. SD is sample SD across three folds; fit time is the final training refit.')
tex+=r'''k-NN gives the highest validation Macro-F1 (0.9917), followed by Logistic (0.9862) and Forest (0.9834). The single tree fits training perfectly but falls to 0.8672 on validation, showing overfitting. AdaBoost is weaker with the tested stumps and settings. The dummy is near chance.

Macro-F1 weights each class equally, so it is the main metric. Accuracy is also useful because the original classes are nearly balanced. AUC uses macro one-versus-rest probabilities; validation AUC is 1.0000 rounded for k-NN, 0.9997 for Logistic, 0.9998 for Forest and 0.9889 for NB. This is a multiclass task, so the binary PR-AUC requirement does not apply. Every model's per-class precision/recall/F1 and confusion matrices are in the CSV results.

To test imbalance, I keep about a quarter of training digits 8 and 9, leaving 912 training rows. The same rows and validation set are used with and without balanced logistic weights. Macro-F1 rises from 0.9516 to 0.9717. Recall rises from 0.8286 to 0.9714 for digit 8, and from 0.7778 to 0.8333 for digit 9. Class-wise errors show which classes benefit; overall accuracy alone may hide minority failures.

The selected tree uses entropy, unrestricted depth, leaf size 1 and pruning alpha 0. Forest uses 50 trees, depth 10 and sqrt features. AdaBoost uses 80 estimators/rate 1; Gradient Boosting uses 80/rate .15. More complexity is not always better. Full train/CV grids compare Gini versus entropy, depth, leaf size and pruning, and all requested ensemble settings.
'''
tex+=figure('small_tree','Small explanatory tree. Coordinates identify the pixel row and column.','.82')
tex+=r'''Three paths: (1) center pixel $\leq.5$, lower-left $\leq3.5$, upper-right $\leq6.5$ predicts 5 (row 19 is actually 9); (2) the same first two tests with upper-right $>6.5$ predicts 9 (row 936); (3) center $\leq.5$, lower-left $>3.5$, upper-right $\leq.5$ predicts 4 (row 1301). Shallow rules can mix similar shapes.

Validation permutation importance cross-checks built-in importance for all four tree models. Forest's top built-in pixel is (2,5), also top by permutation. Correlated pixels can share or hide importance; many possible split thresholds can bias built-in importance. Permuting pixels can also create unrealistic images. Full importance tables and complexity plots are supplied separately.
'''
tex+=r'''\clearpage\subsection*{Regression (Q3)}
'''
tex+=table(rv,'Regression validation results; MAE/RMSE use progression-score units. R2 is dimensionless.')
tex+=r'''Training CV selects Ridge alpha 1 and Lasso alpha .1. Ridge is kept as the regression choice even though OLS is slightly better on validation. The nonlinear forest does not help on this small dataset.

Correlated inputs make OLS coefficients unstable: s1/s2 coefficients are -166.56/114.40 after min--max scaling. Ridge changes them to -11.15/-17.70. Lasso sets s2 to zero and leaves nine nonzero coefficients. Ridge spreads effects across correlated variables; Lasso may keep one and drop another. These coefficients are associations, not causes. Full coefficients are saved.
'''
tex+=figure('regression_complexity','More depth reduces training error but eventually increases CV error.','.62')
tex+=r'''Depth one underfits (CV RMSE 63.10). Depth two improves to 61.64. The unrestricted tree reaches zero training error but CV RMSE 76.27. This shows the bias--variance trade-off: extra flexibility helps training fit but can hurt new examples.
'''
tex+=figure('regression_diagnostics','Ridge validation diagnostics; residual = actual minus predicted.','.86')
tex+=r'''Predictions compress the extremes. High actual scores are often underestimated, and low scores overestimated. Large errors in both directions suggest missing information or a model that is too simple. The small validation sample does not prove a specific error mechanism. MAE is less affected by large errors than RMSE, so both are reported.
\clearpage\section{Error analysis, robustness, uncertainty, and limitations}
\subsection*{Validation errors (Q2e and Q3e)}
The finalized NB model makes 33 validation errors. The following are the first ten errors in the fixed validation order, not selected using test labels. Shape descriptions are observations and possible explanations, not proven causes.
'''
tex+=figure('validation_errors','Actual NB validation errors. Titles show row ID: true digit to prediction. The figure includes two additional examples.','.88')
errs=[['838: 3 to 9','Strong upper/right stroke; loop ambiguity.'],['1572: 9 to 7','Slanted descender and border ink dominate.'],['387: 1 to 9','Thick upright stroke with an upper hook.'],['539: 3 to 8','Faint two-lobe curve resembles an open 8.'],['579: 3 to 9','Upper loop nearly closes; lower curve is weak.'],['916: 1 to 2','Slanted stroke ends in a broad foot.'],['599: 3 to 2','Top/base bars and diagonal resemble a 2.'],['1454: 9 to 3','Open upper loop; confidence is only 0.604.'],['770: 4 to 7','Weak crossbar hides the usual 4 junction.'],['361: 9 to 7','Compressed upper loop and long descender.']]
tex+=paragraphs([['Row: true to predicted','Input pattern']]+errs,'Ten validation error cases.',[.23,.70])
tex+=r'''These errors mainly involve loops, slant and stroke width. Training-only shift/slant augmentation and local gradient features could help. NB often gives wrong predictions very high confidence, so validation-based calibration or a review option could also help. These are proposals; no changes were made using test labels.
'''
tex+=table(read('large_residuals')[['row_id','actual','predicted','residual','bmi','bp']],'Five largest Ridge validation residuals, with two baseline inputs.')
tex+=r'''Row 102 has a moderate baseline profile but a very high outcome. Row 290 has high BMI and BP, but its severe outcome is still underestimated. Row 77 has low BMI/BP yet a high outcome. Row 205 has elevated inputs but a low outcome, causing overprediction. Row 190 has moderate BMI and raised BP, but more severe progression than predicted. Unmeasured factors or interactions may matter; these are not diagnoses.
\clearpage\subsection*{Robustness and uncertainty (Q5a--c)}
The four finalized candidates are Logistic, NB, k-NN and Forest. Their CV means and SDs are in the classification table; exact fold scores are saved. These are tuning-fold results, not unbiased post-selection estimates.

For robustness, the same validation rows get the same seeded Gaussian pixel noise, clipped to 0--16. Nonzero standard deviations are 1, 2 and 4; zero is the clean baseline. No model is retrained.
'''
tex+=figure('robustness','Macro-F1 under three noise severities and the clean baseline.','.72')
tex+=r'''At severity four, Forest reaches F1 0.8432, k-NN 0.8035, Logistic 0.7792 and NB 0.0899. NB is especially sensitive: noise changes blank or low-variance pixels that its likelihood model treats strongly. This is a plausible explanation, not a separate ablation. One noise draw controls the comparison but does not show variation across draws.

A paired bootstrap resamples the same 360 validation images for both k-NN and Logistic, 2,000 times. The F1 difference (k-NN minus Logistic) is 0.0055, with a percentile 95\% interval of [-0.0075, 0.0193]. Because zero is included, the validation evidence does not show a clear winner. It also does not prove equivalence. The interval conditions on the fitted models and excludes retraining uncertainty and unknown writer dependence.

\textbf{Limitations:} one split, small datasets and small grids limit the conclusions. Digits has no writer IDs, so performance on new writers is uncertain. Validation is reused for development, and CV is reused after tuning. Noise is only one possible corruption. Timing varies by hardware. The diabetes results are not suitable for clinical decisions.
\clearpage\section{Final model-selection rationale and test-set evaluation}
Before viewing test results, I compare clean F1, mean noise-study F1, interpretability, cost and simplicity. Default weights are .50/.25/.10/.10/.05. Interpretability/simplicity ratings out of five are Logistic 4/4, NB 4/5, k-NN 3/5 and Forest 2/3. These are subjective: Logistic has relatively readable coefficients; Forest needs many trees.

Cost utility is $(1/(1+t)+1/(1+q/10))/2$, where $t$ is refit seconds and $q$ is prediction microseconds per row. Other criteria already lie between zero and one. The cost scales are practical choices, not measured deployment requirements.
'''
tex+=table(read('selection_criteria').rename(columns={'interpretability':'Interpret.','performance':'Clean F1','robustness':'Noise mean'}),'Selection criteria; higher is better.')
winners=[['Default','.50/.25/.10/.10/.05','Logistic'],['Performance-heavy','.75/.15/.03/.04/.03','KNN'],['Explanation-heavy','.25/.15/.35/.10/.15','Logistic'],['Cost-heavy','.25/.15/.10/.40/.10','Logistic'],['Robustness-heavy','.25/.55/.05/.10/.05','KNN']]
tex+=paragraphs([['Scenario','Weights in the same criterion order','Winner']]+winners,r'Weight sensitivity. Exact utilities are saved in selection\_sensitivity.csv.',[.25,.48,.18])
tex+=r'''The default rule selects Logistic. Other reasonable weights select k-NN, so there is no weight-independent winner. Forest is best at the largest noise level, but the chosen robustness score averages all levels. Hyperparameters and this selection rule are saved before test evaluation.
'''
tex+=table(test.rename(columns={'roc_auc_ovr_macro':'Macro OvR AUC'}),'One final test evaluation of all frozen classifiers.')
tex+=table(rt,'Final regression test evaluation. Ridge remains the CV-selected model.')
tex+=r'''Logistic gets test accuracy 0.9583 and F1 0.9587. k-NN scores higher, but test results do not change the frozen choice. Ridge gets RMSE 51.50 and R2 0.5784; OLS is slightly better on this test, but Ridge remains the pre-test choice. Full per-class test scores, predictions and confusion matrices are saved for every model.
'''
tex+=r'''\clearpage\section{LLM Usage Disclosure}
OpenAI Codex helped design and write the code, ran the experiments, generated plots, and drafted and shortened this report. All numerical results come from actual execution. The student supplied the name and ID. Independent student verification is not claimed. The student should check the work and the course rules on assistance before submission.
\section{References and reproducibility appendix}
\begin{enumerate}
\item Scikit-learn, digits dataset documentation; original source: UCI Optical Recognition of Handwritten Digits.\newline
\url{https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html}
\item Scikit-learn, diabetes dataset documentation. Original study: Efron et al. (2004), \emph{Least Angle Regression}.\newline
\url{https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html}
\item Scikit-learn, \emph{Common pitfalls and recommended practices}.\newline
\url{https://scikit-learn.org/1.7/common_pitfalls.html}
\end{enumerate}
References accessed November 3, 2026. All models use scikit-learn implementations.

\textbf{Reproduce from the package root (Python 3.12):}
\begin{verbatim}
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/run_experiments.py
python code/verify_artifacts.py
python code/build_report.py
cd report
tectonic report.tex
\end{verbatim}
Tectonic 0.17.0 compiled the PDF; XeLaTeX also supports the source. The first compile may download LaTeX files. Dataset loading needs no separate download. The supplied CSV snapshots and split indices preserve the exact inputs.

\textbf{Where the details are:} \texttt{results/tables/} contains the complete data audit, class counts, grids, per-class scores, confusion matrices, importance, coefficients, residuals and selection results. \texttt{results/figures/} contains all saved plots, including the ensemble complexity and bootstrap plots. \texttt{results/summary.json} records configurations, fold scores and environment. \texttt{results/frozen\_decisions.json} is written before the final test routine. The checklist maps each assignment item to its evidence.

The shorter report summarizes the same completed experiments. It does not replace them with invented results. Rerunning repeats the fixed protocol; changing settings after reading test scores would invalidate the untouched-test claim. Timing can vary across runs.

\textbf{Submission:} add an actual public or instructor-accessible GitHub/Colab URL to the first page and recompile. The archive is \texttt{CENG463\_Midterm\_330201099.zip}. It has not been uploaded to a repository or submitted through Microsoft Teams.
\end{document}
'''
OUT.mkdir(exist_ok=True); (OUT/'report.tex').write_text(tex)
print('Wrote short report:',OUT/'report.tex')
