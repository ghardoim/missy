# Arquitetura do ACV

O ACV expande o monólito Django do Missy. Ele usa `accounts.User`, `people.Person`, Groups/Permissions, banco principal, templates, DRF e o storage configurado. `SystemSettings.load()` continua sendo a identidade da única igreja da instalação.

Apps:

- `classrooms`: perfil de aluno, vínculo familiar, turma e matrícula;
- `learning`: CMS, assets, versões, atividades, publicação, liberação, execução, progresso e auditoria;
- `orion`: recomendações determinísticas;
- `rewards`: catálogo, associação à versão e concessão;
- `notifications`: caixa interna, preferências e contrato de provider.

As views HTML seguem os decorators de permissão do Missy. Operações multi-registro usam `transaction.atomic()`; unicidades no banco protegem liberações, progressos, tentativas agregadas, recomendações e recompensas contra duplicação. Não há dependência entre ACV e reconhecimento facial.

Uma evolução multi-tenant exigiria introduzir uma entidade de instalação e escopo em todas as consultas, arquivos e jobs. Isso deve ser uma migração arquitetural separada; neste MVP cada deployment continua representando uma igreja.
