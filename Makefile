JOBNAME := 讲义
JOBS ?= 16

.PHONY: all pdf fast ch gitbook gitbook-local clean clean-tikz help

all: pdf

help:
	@echo "用法:"
	@echo "  make [JOBS=16]             并行缓存全书 TikZ 图并编译 $(JOBNAME).pdf"
	@echo "  make fast                  增量编译 $(JOBNAME).pdf（仅重编改动文字/改动图）"
	@echo "  make ch CH=s2-01-ppo-grpo  仅编译单章（复用全书 .aux 与 tikz-cache）"
	@echo "  make gitbook               使用 pandoc + xelatex 生成 GitBook 页面到 gitbook/"
	@echo "  make gitbook-local         纯 Python 生成 GitBook 页面与 SVG 配图（无需 TeX）"
	@echo "  make clean                 清理 LaTeX 临时文件（保留 tikz-cache/）"
	@echo "  make clean-tikz            清理 TikZ 缓存并强制全图重绘"

pdf:
	@mkdir -p tikz-cache
	xelatex -8bit -shell-escape -no-pdf -interaction=nonstopmode -jobname="$(JOBNAME)" '\def\TIKZLISTANDMAKE{1}\input{main}'
	@if [ -s "$(JOBNAME).makefile" ]; then $(MAKE) -j$(JOBS) -f "$(JOBNAME).makefile"; fi
	latexmk -interaction=nonstopmode

fast:
	@mkdir -p tikz-cache
	latexmk -interaction=nonstopmode

CH_BASE = $(basename $(notdir $(CH)))
CH_TARGET = chapters/$(CH_BASE)

ch:
	@if [ -z "$(CH)" ]; then echo "错误: 请指定章节，例如 make ch CH=s2-01-ppo-grpo"; exit 1; fi
	@if [ ! -f "$(CH_TARGET).tex" ]; then echo "错误: 未找到 $(CH_TARGET).tex"; exit 1; fi
	@mkdir -p tikz-cache
	xelatex -8bit -shell-escape -interaction=nonstopmode -jobname="$(JOBNAME)" '\def\EXTINCLUDEONLY{$(CH_TARGET)}\includeonly{$(CH_TARGET)}\input{main}'

gitbook:
	python3 scripts/gitbook.py -j $(JOBS)

gitbook-local:
	python3 scripts/build_svgs.py
	python3 scripts/sync_gitbook.py

clean:
	latexmk -c
	rm -f "$(JOBNAME).makefile" "$(JOBNAME).figlist" "$(JOBNAME).auxlock"

clean-tikz:
	rm -rf tikz-cache "$(JOBNAME).makefile" "$(JOBNAME).figlist" "$(JOBNAME).auxlock"
