# API ACV v1

Base: `/api/acv/v1/`. A autenticação padrão é a sessão Django e mutações respeitam CSRF.

- `POST auth/student/`: identificador e PIN; inicia sessão;
- `GET releases/`: liberações disponíveis do aluno autenticado;
- `GET releases/{id}/execution/`: estrutura pública e início do progresso;
- `POST progress/{id}/activities/{id}/submit/`: `{response: {...}}`;
- `GET progress/{id}/`: progresso autorizado;
- `GET dossier/` e `GET dossier/{student_id}/`: dossiê próprio ou autorizado;
- `GET family/`: alunos ligados ao responsável.

A serialização de execução nunca inclui `evaluation_config`. O servidor recalcula score, valida matrícula, janela, ordem e limite de tentativas. A API é adequada para um cliente nativo futuro sem exigir frontend separado agora.
