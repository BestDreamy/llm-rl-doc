$pdf_mode = 5;          # xelatex
@default_files = ('main.tex');
$jobname = '讲义';
$xelatex = 'xelatex -8bit -shell-escape %O %S';
system('mkdir -p tikz-cache');
