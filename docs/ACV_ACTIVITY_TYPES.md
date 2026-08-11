# Tipos de atividade

O registro central em `learning.registry` contém validação, serialização pública e avaliação para `TEXT_CONTENT`, `BRIEFING`, `IMAGE`, `AUDIO`, `VIDEO`, `DOCUMENT`, `CLUE`, `SINGLE_CHOICE`, `MULTIPLE_CHOICE`, `TEXT_INPUT`, `CIPHER_CHALLENGE`, `MEMORY_VERSE`, `FAMILY_MISSION` e `FINAL_REPORT`.

Escolhas usam opções públicas `{id, text}` e IDs corretos somente em `evaluation_config`. Texto suporta `NORMALIZED_TEXT`, `SET_MATCH`, `NON_AUTOMATIC` e `SCORE_RANGE`; escolha cobre `EXACT_OPTION` e `MULTIPLE_OPTIONS`; conteúdo e missão usam conclusão manual autenticada. O resultado sempre contém `correct`, `passed`, `score`, `feedback`, `skill_tags`, `verse_references` e `errors`.

Para incluir um tipo: adicione a escolha ao model, implemente um handler, registre-o, exponha campos públicos/privados no CMS e adicione testes. Nunca coloque respostas corretas em `public_config` ou no renderer.
