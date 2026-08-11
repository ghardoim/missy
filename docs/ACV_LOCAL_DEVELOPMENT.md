# Desenvolvimento local do ACV

Use o mesmo fluxo do Missy:

```bash
docker compose build
docker compose up -d postgres redis
docker compose run --rm web python manage.py migrate
docker compose run --rm web python manage.py check
docker compose run --rm web python manage.py test
docker compose run --rm web python manage.py collectstatic --noinput
```

Crie um superusuário e abra `/acv/`. O banco migrado contém zero Casos; crie conteúdo, turma, aluno e recompensa pelo painel. Novas variáveis opcionais: `ACV_MAX_ASSET_BYTES`, `ACV_ORION_ERROR_THRESHOLD` e `ACV_ORION_COMPETENCY_THRESHOLD`.

O manifest PWA habilita instalação responsiva, mas o service worker não armazena páginas autenticadas nem respostas offline. Push externo usa o contrato de provider e permanece desativado sem credenciais.

## Conteúdo fictício opcional

Somente para testes manuais, execute conscientemente:

```bash
docker compose run --rm web python manage.py create_acv_demo --confirm
```

O comando é idempotente, nunca roda automaticamente e cria o Caso fictício `DEMO-ACV`, usuários de demonstração, turma, vínculo familiar, recompensa, versão publicada e liberação. Com `DEBUG=False`, ele permanece bloqueado sem `--allow-production`.
