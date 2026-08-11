# ORION v1

O ORION é determinístico, genérico e executado após tentativas. Ele cria ou atualiza uma recomendação quando erros se repetem na mesma `ScriptureReference` ou quando a média de uma `CompetencyTag` fica abaixo do limite configurado. A chave única por aluno, progresso, tipo e alvo impede duplicação.

Os limites vêm de `ACV_ORION_ERROR_THRESHOLD` e `ACV_ORION_COMPETENCY_THRESHOLD`. Recomendações podem ser resolvidas por `Recommendation.resolve()` e são visíveis no dossiê, na área do aluno e na revisão do líder. Ao concluir um Caso com pendências, o ORION sugere revisão. Nenhuma regra depende de código, título ou conteúdo conhecido.
