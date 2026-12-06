[README.txt](https://github.com/user-attachments/files/35934805/README.txt)
Explicit hybrid deferred correction of the midpoint rule - manuscript package (revised version)

main.pdf   : compiled manuscript
main.tex   : LaTeX source; compile with: pdflatex main.tex (twice)   (figs/ and tables/ must stay next to it)
figs/ tables/ : figures (PDF) and table fragments used by main.tex
               tables/coef.tex   : exact stability coefficients (Appendix A)
               tables/cpu.tex, tables/linalg.tex : CPU times and Jacobian/LU counts (Section 6, CPU-time subsection)
stability_coefficients.txt : exact rational coefficients of R(z) for q=2,3,4 (same numbers as the table in Appendix A)
code/      : dcode.c (C: DC(q), RK baselines, BDF6, extrapolated midpoint GBS), Python drivers,
             exact-arithmetic and Sturm scripts
             build: gcc -O2 -shared -fPIC -o libdcode.so dcode.c -lm
             code/bench/timing.py       : CPU-time benchmark of Section 6.6
                 run: python3 timing.py <path-to-code> out.json F1,B1,F2,B2   (and F3 separately)
             code/bench/mk_cpu_table.py : builds tables/cpu.tex and tables/linalg.tex from the json output
             code/bench/verify_stab.py  : independent SymPy check of Lemma 1, Table 8, the real limits and
                                          the imaginary-axis results

Before submission: replace the archive address in the macro \repourl (top of main.tex) by the DOI of the
public Zenodo/GitHub release of this package.
