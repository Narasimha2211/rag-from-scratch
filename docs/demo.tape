# Regenerate with: vhs docs/demo.tape
Output docs/demo.gif
Set Shell "bash"
Set FontSize 16
Set Width 1100
Set Height 560
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "source .venv/bin/activate && export PS1='$ ' && clear"
Enter
Show

Type "# Hybrid retrieval (BM25 + dense, fused with RRF) + reranking, all from scratch"
Enter
Type `python rag_from_scratch.py --doc data --retrieval hybrid --rerank lexical --query "Why do we use overlap in chunking?" --output json | jq '{answer, sources: [.retrieved[] | "\(.source)  score=\(.score*100|round/100)"]}'`
Enter
Sleep 5s
Type "clear"
Enter

Type "# Measure retrieval quality on labeled queries"
Enter
Type "python eval_retrieval.py"
Enter
Sleep 6s
