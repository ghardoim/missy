# Missy

Missy é a fundação de uma aplicação web para ajudar pastores e líderes a cadastrar pessoas, acompanhar membros e visitantes e registrar aparições por reconhecimento facial. O nome remete a “missão” e à ideia de uma assistente próxima no cuidado da comunidade; não é uma sigla técnica.

Este repositório evolui diretamente do protótipo de webcam que existia em `main.py` e `utils/known_face.py`. A lógica útil foi movida para serviços Django; a captura agora acontece no navegador e o reconhecimento em um processo separado, sem janelas gráficas do OpenCV.

## Escopo e modelo de instalação

Este MVP oferece autenticação, painel responsivo, cadastros de pessoas, ministérios, PGMs, discipulados, eventos com calendário mensal, consentimento facial, múltiplas referências por pessoa, câmeras, captura contínua, aparições deduplicadas e configurações institucionais.

Cada deployment representa **uma única igreja**. O banco, Redis, arquivos de mídia e infraestrutura pertencem a essa instalação. Não há modelo `Church`, seleção de igreja ou isolamento multi-tenant. Os dados institucionais editáveis ficam no singleton `SystemSettings`, obtido no código por `SystemSettings.load()`. Segredos e parâmetros técnicos continuam no `.env`.

## Arquitetura

- `web`: Django, Templates, autenticação, painel, cadastros e endpoint HTTP de frames, servido por Uvicorn/ASGI.
- `recognition-worker`: mesma imagem e mesmo código do `web`; executa `python manage.py recognition_worker`, sem atender HTTP.
- `postgres`: persistência dos cadastros, referências (encodings), aparições e discipulados.
- `redis`: guarda somente o frame mais recente e seus metadados por câmera. O próximo upload sobrescreve o anterior e as chaves expiram.
- volume `media_data`: guarda fotos faciais e o logo. Frames contínuos nunca viram arquivos permanentes.

As apps são `accounts`, `core`, `people`, `cameras`, `appearances`, `followups`, `events` e `recognition`. O usuário customizado deriva de `AbstractUser`; autorização usa Groups e Permissions nativos. Após as migrations são criados/atualizados os grupos `Administrators`, `Pastors`, `Leaders` e `Volunteers`.

O serviço de reconhecimento detecta todos os rostos do frame, calcula encodings e seleciona a referência de menor `face_distance`. A tolerância vem de `SystemSettings`. Um rosto sem correspondência cria um visitante `Visitante-<id>`, uma referência extraída do frame e uma primeira aparição; essa referência evita duplicar o mesmo visitante nos frames seguintes. Aparições repetidas da mesma pessoa/câmera dentro da janela configurada são consolidadas.

## Requisitos

- Docker com Docker Compose v2;
- navegador moderno com `getUserMedia`;
- câmera e HTTPS em acesso remoto (navegadores normalmente permitem webcam apenas em contexto seguro; `localhost` é exceção).

A imagem usa Python 3.11. A escolha é conservadora por sua compatibilidade madura com `dlib`, `face_recognition`, Django e OpenCV headless; não há dependência de bibliotecas gráficas.

## Configuração e primeiro uso

```bash
cp .env.example .env
docker compose up --build -d
docker compose exec web python manage.py migrate
docker compose exec web python manage.py createsuperuser
```

Ao criar um superusuário, o Missy cria automaticamente seu cadastro como membro, vincula a conta a essa pessoa e inclui o usuário no grupo `Leaders`. O nome completo é usado quando informado; caso contrário, o nome de usuário identifica inicialmente o membro.

As migrations **não são executadas automaticamente**, evitando corrida entre `web` e `recognition-worker`. Antes da primeira migration o worker pode registrar que o banco ainda não possui as tabelas e continuará tentando. Depois, acesse <http://localhost:8000/>. O Django Admin fica em <http://localhost:8000/admin/>.

Troque ao menos `DJANGO_SECRET_KEY` e as credenciais do PostgreSQL antes de uso real. Em produção, configure `DJANGO_DEBUG=False`, hosts/origens corretos, HTTPS e um proxy para static/media. Variáveis disponíveis:

- `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS`, `DJANGO_CSRF_TRUSTED_ORIGINS`;
- `DATABASE_URL` e `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`;
- `REDIS_URL`, `TIME_ZONE`, `WEB_PORT`;
- `RECOGNITION_WORKER_SLEEP_SECONDS`, `FRAME_MAX_AGE_SECONDS`, `FRAME_TTL_SECONDS`;
- `MAX_FRAME_UPLOAD_BYTES`, `MAX_FACE_REFERENCE_BYTES`.

Configurações funcionais — nome da igreja, tolerância, deduplicação e limiar de ausência — são editadas em **Configurações** no painel, não no `.env`.

Comandos úteis:

```bash
docker compose ps
docker compose logs -f web
docker compose logs -f recognition-worker
docker compose exec web python manage.py check
docker compose exec web python manage.py test
docker compose exec recognition-worker python manage.py recognition_worker --once
```

## Fluxo operacional

1. Entre com o superusuário e abra **Configurações** para informar os dados da igreja.
2. Em **Pessoas**, cadastre um membro ou visitante. Membros recebem consentimento automaticamente; visitantes permanecem sem consentimento.
3. Em **Ministérios**, organize apenas membros e selecione um ou mais membros ativos como líderes.
4. Em **PGMs**, organize membros e visitantes; a liderança também exige um ou mais membros ativos.
5. Em **Discipulados**, vincule um membro ou visitante a outro membro ativo que será seu discipulador.
6. Em **Eventos**, cadastre as atividades que serão exibidas na agenda e no calendário mensal do painel.
7. No detalhe da pessoa, envie uma foto JPEG/PNG com exatamente um rosto. Zero ou múltiplos rostos são rejeitados com mensagem clara.
8. Em **Câmeras**, crie o dispositivo e ajuste o intervalo (padrão: 1 segundo). Use **Abrir captura** no dispositivo conectado à webcam.
9. Autorize a câmera no navegador. A tela reduz e comprime JPEGs e nunca acumula uploads: se houver envio em curso, o próximo intervalo é ignorado.
10. O endpoint valida token, estado, tipo, tamanho e conteúdo; atualiza o status e sobrescreve o frame no Redis. Ele não reconhece rostos nem cria aparições.
11. O worker retira atomicamente o frame mais recente, ignora frames antigos, reconhece e registra somente aparições fora da janela de deduplicação.

O token concede apenas acesso à página de captura, ao upload e ao resultado visual mais recente daquela câmera. Ele não autentica no painel e pode ser revogado em **Revogar token**. A tela desenha a localização dos rostos e mostra o nome reconhecido ou “Visitante”, mas não recebe cadastro, contato ou histórico das pessoas.

## Importação das imagens do protótipo

Sem confirmação explícita, o comando cria/localiza as pessoas pelo nome do arquivo, mas não importa biometria:

```bash
docker compose exec web python manage.py import_known_faces --path imgs
```

Para uma migração controlada na qual a igreja **já possui consentimento válido** de todas as pessoas:

```bash
docker compose exec web python manage.py import_known_faces --path imgs --assume-consent
```

`--assume-consent` registra o consentimento no sistema e deve ser usado somente quando a base legal/consentimento já tiver sido verificada. Cada arquivo é processado isoladamente; imagens inválidas, sem rosto ou com múltiplos rostos são relatadas sem interromper o lote.

## Privacidade e segurança

- páginas administrativas exigem login e operações usam permissões Django;
- encodings não aparecem nas interfaces e fotos são entregues por view autenticada/autorizada;
- referências de pessoas ativas participam da comparação; membros têm consentimento registrado automaticamente e visitantes permanecem sem consentimento;
- uploads têm tipo, conteúdo e tamanho validados;
- tokens usam alta entropia, comparação segura e rotação/revogação;
- logs usam IDs, não imagens, tokens ou encodings completos;
- frames são temporários no Redis e removidos no consumo ou por TTL;
- câmera e usuário administrativo são credenciais e superfícies separadas.

Cadastros automáticos são visitantes sem consentimento. Ao alterar qualquer pessoa para `MEMBER`, o sistema registra o consentimento automaticamente; ao alterar para `VISITOR`, remove o consentimento. O tipo da pessoa é a única classificação utilizada.

Backups, retenção, política de acesso, HTTPS, proteção do volume e processo formal de consentimento/revogação continuam sendo responsabilidade da implantação. Em desenvolvimento, `DEBUG=True` serve `/media/` diretamente; não use essa configuração em produção. A estrutura usa o storage padrão do Django, facilitando uma troca futura por storage S3 compatível sem implementá-la agora.

## Limitações conhecidas do MVP

- não há automações de ausência/discipulado, notificações, Celery, WebSocket ou snapshots de aparições;
- eventos não possuem recorrência e aparecem no calendário pelo dia de início;
- a lista de encodings é carregada do banco em cada frame; o serviço está isolado para permitir cache posterior;
- há um único worker esperado por instalação; o consumo Redis é atômico e a deduplicação reduz concorrência, mas não é uma fila durável;
- listas usam limites simples, sem paginação completa;
- o painel não possui gráficos avançados;
- o acesso remoto à webcam exige HTTPS configurado fora do Compose de desenvolvimento;
- a revogação remove as referências atuais, mas políticas de backup/expurgo precisam ser definidas pela organização.

## Agência Código da Verdade (ACV)

O ACV é um módulo educacional integrado ao mesmo monólito, banco, autenticação, cadastro de pessoas e storage do Missy. Ele acrescenta CMS de Casos versionados, turmas e matrículas, acesso simplificado de alunos, vínculos familiares, liberação de conteúdo, execução segura no backend, recomendações determinísticas ORION, recompensas, notificações internas, dossiê e API em `/api/acv/v1/`.

Depois de migrar, acesse `/acv/`. A instalação inicia deliberadamente com zero Casos e zero recompensas de conteúdo; todo Caso é criado pelo CMS, sem seed obrigatório. Consulte [a arquitetura](docs/ACV_ARCHITECTURE.md), [desenvolvimento local](docs/ACV_LOCAL_DEVELOPMENT.md) e [status do MVP](docs/ACV_IMPLEMENTATION_STATUS.md).

## Desenvolvimento sem Docker

Use Python 3.11, PostgreSQL e Redis locais. Crie um ambiente virtual, instale `requirements-dev.txt`, configure as variáveis e execute:

```bash
python manage.py migrate
python manage.py runserver
python manage.py recognition_worker
```
