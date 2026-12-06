import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep(r"Each point is one method: dollars per 1{,}000 runs",
    r"To keep it readable, each family shows one variant, chosen by a fixed rule and not by its test result: Jev on the record (our main method), the frozen graph, Qwen3.8-27B on the truncated raw input (the planned LLM baseline), and the released GPT-4o judge; looping, where no generative judge has verdicts, shows the free repeated-action rule. Figure~\ref{fig:paretoall} in the appendix shows every method. Each point is one method: dollars per 1{,}000 runs")
rep(r"The line is the frontier, through the outlined points: no method left of a frontier point is more accurate.",
    r"The line is the frontier over the points shown, through the outlined points: no method left of a frontier point is more accurate.")
rep(r"Figure~\ref{fig:pareto} places every offline method on the test split",
    r"Figure~\ref{fig:pareto} places one variant of each method family, and Figure~\ref{fig:paretoall} in the appendix every offline method, on the test split")
rep(r"\emph{Success.} The frontier runs from",
    r"The numbers below use every method (Figure~\ref{fig:paretoall}). \emph{Success.} The frontier runs from")
rep(r"\section{Prompts}", r"""\section{Cost Against Accuracy, All Methods}
\label{app:paretoall}

\begin{figure*}[h]
\centering
\includegraphics[width=\textwidth]{figs/pareto_all.pdf}
\caption{Every offline method on test ($\dagger$ exploratory), drawn as in Figure~\ref{fig:pareto}, with the frontier recomputed over all points. Two points are on this frontier but not in the main figure: the released Qwen2.5-VL judge (\$5.98 per 1{,}000 runs, F1 75.0) and the graph's whole-run success question with one wording (\$0.64, 73.4), a variant that was not frozen. Unlabelled grey triangles are the other released judges (Claude 3.7 Sonnet, Llama 3.3, GPT-4o mini, AER-C, AER-V).}
\label{fig:paretoall}
\end{figure*}

\section{Prompts}""")
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
