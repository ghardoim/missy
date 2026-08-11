# Autorização do ACV

O provisionamento idempotente preserva permissões existentes e cria `Guardians` e `Students`. `Administrators` recebe permissões atuais; `Pastors` possui visão institucional; `Leaders` gerencia turmas/liberações, mas não recebe `publish_caseversion`; responsáveis e alunos recebem permissões de leitura, enquanto filtros de objeto continuam obrigatórios.

O aluno entra em `/acv/login-aluno/` com `access_identifier` e PIN/senha. O PIN é armazenado por `User.set_password`; e-mail não é exigido. Esse fluxo não altera a autenticação adulta.

Autorização por objeto verifica: pessoa ligada à conta para o próprio aluno; vínculo familiar ativo para o responsável; matrícula e liderança da turma para o líder; versão e liberação correspondentes para cada atividade. IDs enviados pelo cliente nunca definem score, ordem, aluno ou resposta correta.

Assets são entregues por view autenticada quando o usuário possui permissão administrativa ou relação válida com uma execução, turma ou missão familiar.
