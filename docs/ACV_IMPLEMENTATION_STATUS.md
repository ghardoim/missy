# Status de implementação do ACV

Atualizado em 2026-08-10.

## Planejado e implementado

- [x] análise completa do Missy e baseline: 27/27 testes originais passaram;
- [x] branch `feature/acv-mvp`;
- [x] apps `classrooms`, `learning`, `orion`, `rewards`, `notifications`;
- [x] models, constraints e migrations somente estruturais;
- [x] grupos/permissões idempotentes sem remoção das permissões antigas;
- [x] aluno/PIN seguro, responsáveis, vínculos, turmas e matrículas;
- [x] CMS web, estado vazio, assets, versionamento, preview, ordenação, validação e publicação;
- [x] registro dos 14 tipos, avaliação privada e resultado normalizado;
- [x] liberação auditável, execução transacional, tentativas, progresso e critérios;
- [x] ORION v1, recompensas, dossiê e notificações internas;
- [x] painéis administrativo, líder, aluno e responsável;
- [x] API `/api/acv/v1/` e base PWA responsiva;
- [x] auditoria e documentação técnica.
- [x] comando opcional e idempotente `create_acv_demo` para testes manuais.

## Testado

- [x] suíte inicial registrada;
- [x] estado vazio, identidade/PIN, permissões de objeto, publicação, imutabilidade, clonagem e serialização segura;
- [x] publicação/liberação, expiração, avaliação, ORION, conclusão e concessão única;
- [x] fluxo integrado e acesso familiar vinculado;
- [x] imagem Docker reconstruída e `collectstatic` concluído;
- [x] upgrade PostgreSQL sobre base anterior e migrations em PostgreSQL vazio;
- [x] `manage.py check`, suíte final 40/40 e worker `--once`;
- [x] zero Casos/versões/atividades/recompensas após migrations;
- [x] health, login Missy, login ACV e manifest PWA responderam HTTP 200.

## Limitações conhecidas do MVP

- formulários de configuração usam JSON assistido e validado, sem editor visual avançado por tipo;
- push externo é um provider nulo configurável; não há Firebase obrigatório;
- PWA não oferece execução offline de conteúdo sensível;
- multi-tenancy não foi implementado por decisão arquitetural do Missy;
- não há conteúdo ou comando demo obrigatório.

## Bloqueios

- Nenhum bloqueio funcional conhecido nesta etapa.
