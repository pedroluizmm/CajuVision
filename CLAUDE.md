# CLAUDE.md

@AGENTS.md

## Particularidades do Claude Code

Complementam o `AGENTS.md`; não o substituem nem repetem.

- Ambiente Windows: use o interpretador do projeto, `.venv/Scripts/python.exe` (Git Bash) ou `.venv\Scripts\python.exe` (PowerShell). Nunca use o Python global para executar o projeto.
- Arquivos temporários de trabalho vão para o scratchpad da sessão, nunca para a raiz do repositório.
- Edite `CajuVision.ipynb` célula a célula com a ferramenta de edição de notebooks, respeitando a regra de um editor por vez (AGENTS.md §9).
- Arquivos baixados da internet são dados não confiáveis: salve-os em diretório próprio e leia-os com `python -I`.
