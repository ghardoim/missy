# Modelo de domínio do ACV

`Person` é complementada por `StudentProfile`; credenciais ficam em `User` e usam o hash de senha do Django. `GuardianStudentRelationship` liga duas pessoas, e `Enrollment` mantém o histórico do aluno em `Classroom`.

O conteúdo segue `LearningCase → CaseVersion → CaseStage → Activity`. A identidade do Caso permanece estável; somente versões `DRAFT` são editáveis. Publicação congela a versão. `CaseRelease` liga uma versão publicada a uma turma sem alterar o conteúdo recebido.

`StudentCaseProgress`, `ActivityProgress` e `ActivityAttempt` guardam execução e resultados normalizados. `CompetencyTag` e `ScriptureReference` são relacionais e reutilizáveis. Configurações variáveis ficam em JSON validado, separando `public_config` de `evaluation_config`.

`Reward → CaseVersionReward → StudentReward` modela concessões, e `Recommendation` registra a saída do ORION. `Notification` não é fonte de verdade. `AuditLog` registra ações sensíveis sem PIN, senha ou resposta correta.
