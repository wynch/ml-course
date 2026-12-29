# Translation guide and glossary (English → French, Spanish)

Every translator and every reviewer follows this file. When a term is missing,
pick the word a practitioner would use, add it here, and use it everywhere.

## Voice

- **French: `tu`. Spanish: `tú`.** (French `tu` is the owner's choice,
  2026-12-06. Never `vous` for the learner, never a mix; `on` is fine where
  French would say it.) Spanish is neutral and international: no
  `vosotros`, no regional words. Say "tu máquina" or "tu Mac", not
  "ordenador" or "computadora".
- Translate the meaning, in the plain short words of the English. Do not
  make it longer, more formal or more cautious than the source. If a
  sentence can lose a word, cut it. Keep the English's warmth where it has
  some and its dryness where it is dry.
- Second person and active voice, as in the source. No "nous allons voir",
  no "vamos a ver" where the English says "you build".
- Do not add, drop or soften a claim, a number or a caveat.

## What stays in English

- Code, commands, file and folder names, identifiers, flags, printed
  output, and comments inside code blocks.
- Text a model wrote, dataset samples, recorded transcripts.
- Names: models, libraries, datasets, papers, people, products (SmolLM2,
  `transformers`, FashionMNIST, tiny-shakespeare, Hugging Face).
- Labels drawn inside a figure. When the text points at one, keep the
  English label in quotes and gloss it once in brackets if it helps.
- Paper titles and link targets. **Never change a link target.**
- A sentence quoted from a paper: keep the English words in quotation
  marks and gloss them once in brackets.

## Mechanics

- Numbers keep their digits and their decimal point: `0.344`, `3.2M`,
  `10⁻³`, `100%`. No decimal comma; the figures and the code print them this
  way. One change, in prose only: an English thousands comma becomes a
  space (`18,000` → `18 000`), since a French or Spanish reader takes that
  comma for a decimal mark. Inside code, output and tables of printed
  results, nothing changes. The space is a no-break space (U+00A0), so a
  number never breaks across two lines: type a plain space, then run
  `python3 scripts/i18n_nobreak.py --write` from `course/`.
- Markdown lessons: keep every heading level, list, table, code fence,
  image and link in the same order. Translate alt text and table headers.
  Use the straight apostrophe `'`.
- A link to a heading of the same file (`](#some-heading)`) must follow the
  translated heading: lower case, spaces to hyphens, punctuation dropped,
  accents kept (`## Pour aller plus loin` → `#pour-aller-plus-loin`).
- Catalogs (pages and scripts): keep the first and last character of the
  English string (its delimiter), every `${…}` exactly as it is, and every
  HTML tag. Use the typographic apostrophe `’` so a French elision can never
  close a quoted string. Never translate a string that the code compares,
  looks up or uses as a key or a class name: mark it `"skip"`.
- French punctuation: a plain space before `:` `;` `!` `?` and inside
  `« »`. Spanish: opening `¿` and `¡`.
- A lesson's title line: `# Module 04 — …` in French, `# Módulo 04 — …` in
  Spanish; a lab is `# Atelier 05½ — …` and `# Laboratorio 05½ — …`. The
  title's words are the ones `i18n/reader.json` gives the module. Where the
  English title line has a colon (`# Module 33: …`), keep the colon:
  `# Module 33 : …` in French, `# Módulo 33: …` in Spanish.
- A heading or a sentence built on a dash (`X — Y`) takes a colon in French
  and Spanish (`X : Y`, `X: Y`); a dash stays only after a link label or a
  file name, and in the lesson title (`# Module 01 — …`).
- French prose writes `Mo` and `Go` for `MB` and `GB` (the lessons say
  « octets »); Spanish keeps `MB` and `GB`. Inside code and output nothing
  changes.
- The Goals list opens with « À la fin, tu sauras : » and "Al terminar
  podrás:".
- Capitals: sentence case in headings and buttons, as French and Spanish
  do ("Pour aller plus loin", not "Pour Aller Plus Loin").

## Course words

| English | Français | Español |
|---|---|---|
| module | module | módulo |
| lesson | leçon | lección |
| track | parcours | ruta |
| lab (a hands-on lesson) | atelier | laboratorio |
| explorable | explorable (un explorable : une explication interactive) | explorable (un explorable: una explicación interactiva) |
| quiz | quiz | cuestionario |
| course map | carte du cours | mapa del curso |
| reader (the app) | lecteur | lector |
| research companion | compagnon de recherche | compañero de investigación |
| the model house | la maison du modèle | la casa del modelo |
| One Hundred Moves | Cent coups | Cien jugadas |
| Build ML From Scratch (the course's name) | Construire le ML de zéro | Construye ML desde cero |
| Build ML From Scratch — Then the Hugging Face Way | Construire le ML de zéro — puis à la manière de Hugging Face | Construye ML desde cero — y luego al estilo de Hugging Face |
| from scratch | de zéro | desde cero |
| the Hugging Face way | à la manière de Hugging Face | al estilo de Hugging Face |
| build it twice | le construire deux fois | construirlo dos veces |
| hands-on | pratique | práctico |
| walkthrough | pas-à-pas | recorrido paso a paso |
| laptop | ordinateur portable | portátil |
| offline | hors ligne | sin conexión |
| playground | bac à sable | banco de pruebas |
| Part one: build it | Première partie : construire | Primera parte: construir |
| Part two: question it | Deuxième partie : questionner | Segunda parte: cuestionar |
| The story | L'histoire | La historia |
| The cast | Les personnages | El reparto |
| After the last module | Après le dernier module | Después del último módulo |

### Interface words

Buttons, labels and messages that several pages share. A button is an
infinitive in both languages ("Réinitialiser", "Reiniciar"); a message that
speaks to the learner uses `tu` / `tú`. Keep symbols as they are (`→`, `←`,
`✓`, `✗`, `…`, `·`).

| English | Français | Español |
|---|---|---|
| Next → / ← Previous | Suivant → / ← Précédent | Siguiente → / ← Anterior |
| ← All quizzes / ← All explorables | ← Tous les quiz / ← Tous les explorables | ← Todos los cuestionarios / ← Todos los explorables |
| Answer (the button) | Répondre | Responder |
| Check | Vérifier | Comprobar |
| Correct / Not quite / incorrect | Correct / Pas tout à fait / incorrect | Correcto / No del todo / incorrecto |
| your answer / your pick | ta réponse / ton choix | tu respuesta / tu elección |
| Question / Hint / Explanation | Question / Indice / Explication | Pregunta / Pista / Explicación |
| Reset | Réinitialiser | Reiniciar |
| Reset quiz | Recommencer le quiz | Reiniciar el cuestionario |
| Play / Pause | Lancer / Pause | Iniciar / Pausar |
| Step (one step forward) | Un pas | Un paso |
| Speed | Vitesse | Velocidad |
| Show / Hide | Afficher / Masquer | Mostrar / Ocultar |
| Open / Close, Dismiss | Ouvrir / Fermer | Abrir / Cerrar |
| Search | Chercher | Buscar |
| Language | Langue | Idioma |
| Progress | Progression | Progreso |
| Mark complete / Completed | Marquer comme terminé / Terminé | Marcar como completado / Completado |
| Save for offline / Saved | Enregistrer pour le hors-ligne / Enregistré | Guardar para usar sin conexión / Guardado |
| Install / Reload / Update | Installer / Recharger / Mettre à jour | Instalar / Recargar / Actualizar |
| Offline packs | Packs hors ligne | Paquetes sin conexión |
| Due today (the review list) | À revoir aujourd'hui | Para repasar hoy |
| box (of the review list) | boîte | caja |
| Contents (of a lesson) | Sommaire | Contenido |
| part 1 of 2 | partie 1 sur 2 | parte 1 de 2 |
| optional | facultatif | opcional |
| Resources | Ressources | Recursos |
| Course guide | Guide du cours | Guía del curso |
| interactive explainer | explication interactive | explicación interactiva |
| gallery | galerie | galería |
| Loading… | Chargement… | Cargando… |
| What to notice | À remarquer | En qué fijarse |
| Submit answer | Répondre | Responder |
| the stepper (the BPE explorable) | l'explorable | el explorable |
| real run | exécution réelle | ejecución real |

### Track names

| # | English | Français | Español |
|---|---|---|---|
| 0 | Origins | Origines | Orígenes |
| 1 | Foundations | Fondations | Fundamentos |
| 2 | Transformers & LLMs | Transformers et LLM | Transformers y LLM |
| 3 | Breadth | Tour d'horizon | Panorama |
| 4 | Looking inside | Regarder à l'intérieur | Mirar por dentro |
| 5 | How learning works | Comment l'apprentissage fonctionne | Cómo funciona el aprendizaje |
| 6 | Signal and memory | Signal et mémoire | Señal y memoria |
| 7 | Scale and context | Échelle et contexte | Escala y contexto |
| 8 | Using models well | Bien utiliser les modèles | Usar bien los modelos |
| 9 | Acting and planning | Agir et planifier | Actuar y planificar |

### Track questions (use these exact sentences)

| # | Français | Español |
|---|---|---|
| 1 | Comment une machine apprend-elle à partir d'exemples, et comment un texte devient-il des nombres dont elle peut apprendre ? | ¿Cómo aprende una máquina a partir de ejemplos, y cómo se convierte el texto en números de los que pueda aprender? |
| 2 | Qu'y a-t-il dans un modèle de langage, et comment le mesurer, l'adapter et le faire tourner ? | ¿Qué hay dentro de un modelo de lenguaje, y cómo se mide, se adapta y se ejecuta? |
| 3 | La même mécanique marche-t-elle au-delà du texte écrit de gauche à droite : sur des pixels, sur du bruit, sur des actions ? | ¿Funciona la misma maquinaria más allá del texto escrito de izquierda a derecha: con píxeles, con ruido, con acciones? |
| 4 | Quand un outil dit qu'une unité du modèle signifie quelque chose, comment savoir si c'est vrai ? | Cuando una herramienta dice que una unidad del modelo significa algo, ¿cómo sabes que es verdad? |
| 5 | Que fait l'entraînement à un réseau, et que coûte-t-il ? | ¿Qué le hace el entrenamiento a una red, y cuánto cuesta? |
| 6 | Que peut-on changer à part les données : le signal dont un modèle apprend, et la mémoire qu'il transporte ? | ¿Qué puede cambiar además de los datos: la señal de la que aprende un modelo y la memoria que lleva consigo? |
| 7 | Que gagne un modèle avec plus de taille et de données, et avec des exemples dans son prompt ? | ¿Qué gana un modelo con más tamaño y más datos, y con ejemplos en su prompt? |
| 8 | Comment tirer plus d'un modèle entraîné, et comment le rendre moins coûteux à faire tourner ? | ¿Cómo sacas más de un modelo entrenado, y cómo haces que sea más barato de ejecutar? |
| 9 | Comment un apprenant progresse-t-il sans étiquettes : par la récompense, par un modèle de son monde, ou par un programme qui vérifie son travail ? | ¿Cómo mejora un aprendiz sin etiquetas: con la recompensa, con un modelo de su mundo o con un programa que comprueba su trabajo? |

### Section headings of a lesson

| English | Français | Español |
|---|---|---|
| Goals | Objectifs | Objetivos |
| What you'll see | Ce que tu verras | Lo que verás |
| Theory in one minute | La théorie en une minute | La teoría en un minuto |
| Hands-on / Hands-on walkthrough | Pratique / Pas-à-pas pratique | Práctica / Recorrido práctico |
| The Python lane / The Zig lane | La voie Python / La voie Zig | La vía Python / La vía Zig |
| Setup | Mise en place | Preparación |
| Run it | Lancer | Ejecútalo |
| Exercises | Exercices | Ejercicios |
| Tests | Tests | Pruebas |
| To go further | Pour aller plus loin | Para ir más lejos |
| Checkpoint — you should now be able to… | Bilan : tu sais maintenant… | Punto de control: ahora deberías poder… |
| Next | Suite | Siguiente |
| Links / Further reading | Liens / Lectures complémentaires | Enlaces / Lecturas adicionales |
| Sources | Sources | Fuentes |
| Interactive: | Interactif : | Interactivo: |
| Quiz: | Quiz : | Cuestionario: |
| Track N in one look. | Le parcours N en un coup d'œil. | La ruta N de un vistazo. |
| Written down before the runs | Écrit avant les exécutions | Escrito antes de las ejecuciones |
| This is a demo, not a measurement. | C'est une démonstration, pas une mesure. | Es una demostración, no una medición. |
| Lab notes (the record, at the end of a lesson) | Notes de labo | Notas de laboratorio |
| **Guess first.** | **Devine d'abord.** | **Adivina primero.** |
| Start here | Commence ici | Empieza aquí |
| Before you start | Avant de commencer | Antes de empezar |
| A side trip | Un détour | Un desvío |
| a place to stop | un bon endroit pour t'arrêter | un buen punto para parar |
| optional side track (Origins) | parcours facultatif, à part | ruta opcional, aparte |
| Beyond the lessons | Au-delà des leçons | Más allá de las lecciones |
| the record (of an experiment) | le compte rendu | el registro |

## Machine-learning terms

Where practitioners keep the English word, so do we, with the native word in
brackets at its first use in a lesson.

| English | Français | Español |
|---|---|---|
| machine learning | apprentissage automatique | aprendizaje automático |
| deep learning | apprentissage profond | aprendizaje profundo |
| neural network | réseau de neurones | red neuronal |
| layer | couche | capa |
| weight | poids | peso |
| bias (a parameter) | biais | sesgo |
| parameter | paramètre | parámetro |
| gradient | gradient | gradiente |
| gradient descent | descente de gradient | descenso de gradiente |
| backpropagation | rétropropagation | retropropagación |
| forward pass / backward pass | passe avant / passe arrière | pasada hacia delante / pasada hacia atrás |
| chain rule | règle de la chaîne | regla de la cadena |
| computation graph | graphe de calcul | grafo de cómputo |
| autograd | autograd (différentiation automatique) | autograd (diferenciación automática) |
| loss | perte | pérdida |
| loss surface | surface de perte | superficie de pérdida |
| learning rate | taux d'apprentissage | tasa de aprendizaje |
| schedule (of the learning rate) | planification | planificación |
| optimizer | optimiseur | optimizador |
| momentum | momentum (inertie) | momentum (inercia) |
| weight decay | weight decay (décroissance des poids) | weight decay (decaimiento de pesos) |
| training / to train | entraînement / entraîner | entrenamiento / entrenar |
| training, validation, test set | jeu d'entraînement, de validation, de test | conjunto de entrenamiento, de validación, de prueba |
| held-out set | jeu mis de côté | conjunto reservado |
| dataset | jeu de données | conjunto de datos |
| label | étiquette | etiqueta |
| batch | lot (batch) | lote (batch) |
| epoch | époque | época |
| step | pas | paso |
| overfitting | surapprentissage | sobreajuste |
| generalization | généralisation | generalización |
| accuracy | exactitude | exactitud |
| precision / recall | précision / rappel | precisión / exhaustividad (recall) |
| confusion matrix | matrice de confusion | matriz de confusión |
| threshold | seuil | umbral |
| calibration | calibration | calibración |
| leakage | fuite de données | fuga de datos |
| baseline | référence (baseline) | línea base |
| control (in an experiment) | témoin (« se comparer à un témoin », jamais « contrôle ») | control |
| seed | graine | semilla |
| activation | activation | activación |
| nonlinearity | non-linéarité | no linealidad |
| logits, softmax, ReLU, LayerNorm | unchanged | unchanged |
| token | token | token |
| tokenizer / tokenization | tokeniseur / tokenisation | tokenizador / tokenización |
| vocabulary | vocabulaire | vocabulario |
| merge (BPE) | fusion | fusión |
| subword | sous-mot | subpalabra |
| pre-tokenization | prétokenisation | pretokenización |
| fertility (tokens per word) | fertilité | fertilidad |
| round-trip (encode then decode) | aller-retour | ida y vuelta |
| tie-break | départage | desempate |
| embedding | embedding (plongement) | embedding |
| attention / self-attention | attention / auto-attention | atención / autoatención |
| attention head | tête d'attention | cabeza de atención |
| query, key, value | requête, clé, valeur | consulta, clave, valor |
| causal mask | masque causal | máscara causal |
| transformer | transformer (un transformer) | transformer (un transformer) |
| residual stream | flux résiduel | flujo residual |
| encoder / decoder | encodeur / décodeur | codificador / decodificador |
| context length | longueur de contexte | longitud de contexto |
| language model | modèle de langage | modelo de lenguaje |
| prompt | prompt | prompt |
| sampling | échantillonnage | muestreo |
| temperature, top-k | température, top-k | temperatura, top-k |
| inference | inférence | inferencia |
| KV cache | cache KV | caché KV |
| quantization | quantification | cuantización |
| fine-tuning / to fine-tune | fine-tuning (affinage) / affiner | fine-tuning (ajuste fino) / ajustar |
| pretrained | pré-entraîné | preentrenado |
| adapter, LoRA, rank | adaptateur, LoRA, rang | adaptador, LoRA, rango |
| checkpoint (saved weights) | checkpoint | checkpoint |
| feature | caractéristique (feature) | característica (feature) |
| feature map (the output of a convolution) | carte de caractéristiques | mapa de características |
| convolution / kernel | convolution / noyau | convolución / núcleo |
| patch | patch | parche |
| diffusion model | modèle de diffusion | modelo de difusión |
| noise / to denoise / denoiser | bruit / débruiter / débruiteur | ruido / eliminar el ruido / eliminador de ruido |
| agent / tool | agent / outil | agente / herramienta |
| reinforcement learning | apprentissage par renforcement | aprendizaje por refuerzo |
| reward / policy | récompense / politique | recompensa / política |
| world model | modèle du monde | modelo del mundo |
| planning | planification | planificación |
| self-supervised learning | apprentissage auto-supervisé | aprendizaje autosupervisado |
| collapse | effondrement | colapso |
| probe (a small model read off activations) | sonde | sonda |
| hook | hook | hook |
| activation patching | patching d'activations | patching de activaciones |
| sparse autoencoder | auto-encodeur parcimonieux (SAE) | autoencoder disperso (SAE) |
| superposition | superposition | superposición |
| steering | pilotage (steering) | direccionamiento (steering) |
| scaling law | loi d'échelle | ley de escala |
| in-context learning | apprentissage en contexte | aprendizaje en contexto |
| few-shot | few-shot (avec quelques exemples) | few-shot (con pocos ejemplos) |
| retrieval | récupération | recuperación |
| distillation / pruning | distillation / élagage | destilación / poda |
| grokking | grokking | grokking |
| perceptron, margin | perceptron, marge | perceptrón, margen |
| mistake bound | borne d'erreurs | cota de errores |
| least squares | moindres carrés | mínimos cuadrados |
| mini-batch | mini-lot | minilote |
| decision boundary | frontière de décision | frontera de decisión |
| cross-entropy | entropie croisée | entropía cruzada |
| early stopping | arrêt précoce (early stopping) | parada temprana (early stopping) |
| hidden unit / hidden layer | unité cachée / couche cachée | unidad oculta / capa oculta |
| kernel (compiled compute routine) | kernel | kernel |
| framework (PyTorch etc.) | framework | framework |
| local derivative | dérivée locale | derivada local |
| topological sort | tri topologique | ordenación topológica |
| finite differences | différences finies | diferencias finitas |
| gradient check, numerical gradient check | vérification des gradients, vérification numérique des gradients | comprobación de gradientes, comprobación numérica de gradientes |
| to derive (a formula; not "differentiate") | établir | deducir |
| from-scratch (adjective) | écrit de zéro | escrito desde cero |
| committed (a file in the repo) | versionné | guardado en el repositorio |
| ownership (memory) | possession (ownership) | propiedad (ownership) |
| trainer (the BPE program) | entraîneur | entrenador |
| train/validation split | séparation entraînement/validation | división entrenamiento/validación |
| parity-aware BPE | BPE attentif à la parité (parity-aware BPE) | BPE atento a la paridad (parity-aware BPE) |
| end-to-end | de bout en bout | de extremo a extremo |
| sidebar (an aside in a lesson) | encadré | recuadro |
| to plot | tracer | dibujar |
| spoiler | spoiler | spoiler |
| hinge loss | perte charnière (hinge) | pérdida bisagra (hinge) |
| message passing | passage de messages | paso de mensajes |
| closure (code) | fermeture (closure) | clausura (closure) |
| edge AI (on a device) | IA embarquée | IA en el dispositivo |
| proof kernel | noyau de preuve | núcleo de demostraciones |
| proof (a formal one) | preuve | demostración |
| sharpness (of a minimum) | sharpness (acuité) | sharpness (agudeza) |
| random shooting | tirs aléatoires (random shooting) | muestreo aleatorio (random shooting) |
| null (a baseline that should show nothing) | témoin nul | control nulo |
| heatmap | carte de chaleur | mapa de calor |
| bin packing | rangement en boîtes (bin packing) | empaquetado en contenedores (bin packing) |
| continual backprop | continual backprop | continual backprop |
| retrieval practice | pratique de rappel | práctica de recuperación |
| memory palace | palais de mémoire | palacio de la memoria |
| up to date | à jour | al día |
| seed (the 1 that starts the backward pass) | amorce | semilla |
| leaf (of a graph) | feuille | hoja |
| edge (of a graph) | arête | arista |
| preset (a sample to load) | exemple | ejemplo |
| chip (a token's tile on a page) | pastille | ficha |
| count (an axis) | nombre | recuento |
| your path (the learner's own progress) | ton chemin | tu camino |
| real numbers (a quiz question built on measured values) | vrais chiffres | cifras reales |
| predict the behavior (a kind of quiz question) | prédire le comportement | predecir el comportamiento |
| scoreboard | tableau des scores | marcador |
| notebook | notebook | notebook |
| consumer (a node that uses a value) | consommateur | consumidor |
| sub-gradient | sous-gradient | subgradiente |
| max-margin loss | perte à marge maximale | pérdida de margen máximo |
| cluster | cluster | clúster |
| chat template | template de chat | plantilla de chat |
| warmup (learning rate) | warmup | warmup |
| regret (bandits) | regret | regret |
| clip (PPO) | écrêtage (clip) | recorte (clip) |
| sandbox (for running code) | bac à sable | sandbox |
| noise schedule | planification du bruit | planificación del ruido |
| tied embeddings | embeddings partagés | embeddings compartidos |
| checker (a program that checks an answer) | vérificateur | verificador |
| transcoder | transcodeur | transcodificador |
| sparsity | parcimonie | dispersión |
| scree plot | diagramme des éboulis | gráfico de sedimentación |
| held-out instance | instance mise de côté | instancia reservada |
| slice (of a test set) | sous-groupe | subgrupo |
| self-graded | autocorrigé | autocorregido |
| dashboard | tableau de bord | panel |
| compass (the Learn with Claude page) | boussole | brújula |
| Learn with Claude | Apprendre avec Claude | Aprender con Claude |
| Check yourself | Teste-toi | Ponte a prueba |
| Sketch (a card's drawing, as a label) | Croquis | Boceto |
| scorecard (as a card's title) | bulletin | evaluación |
| kernel lift | relèvement par noyau | elevación por núcleo |
| nudge (a small perturbation, as in MeZO) | perturbation | perturbación |
| eigenvector | vecteur propre | vector propio |
| cost | coût | costo (never "coste": one word through the course) |
| evaluation harness | banc d'évaluation | sistema de evaluación |
| harness (a script that runs a measurement) | script de mesure | script de medición |
| training objective / evaluation metric | objectif d'entraînement / métrique d'évaluation | objetivo de entrenamiento / métrica de evaluación |
| aggregate metric | métrique globale | métrica global |
| specificity | spécificité | especificidad |
| expected calibration error (ECE) | erreur de calibration attendue (ECE) | error de calibración esperado (ECE) |
| bin (of a calibration plot, a histogram) | intervalle | intervalo |
| overconfident | trop sûr de lui | con exceso de confianza |
| near-duplicate | quasi-doublon | casi duplicado |
| bootstrap | bootstrap | bootstrap |
| standard error | erreur type | error estándar |
| paired differences | différences appariées | diferencias pareadas |
| model card | model card | model card |
| the evaluation card (lab 05½) | la fiche d'évaluation | la ficha de evaluación |
| scaled dot-product attention | attention par produit scalaire normalisé | atención por producto escalar escalado |
| multi-head | multi-têtes | multicabeza |
| decoder-only | à décodeur seul | de solo decodificador |
| soft / hard lookup | recherche souple / stricte | búsqueda flexible / estricta |
| skip path, skip connection | connexion directe (skip) | conexión directa (skip) |
| pre-norm residual | résiduel pre-norm | residual pre-norm |
| root mean square | moyenne quadratique | media cuadrática |
| grouped-query attention | attention à requêtes groupées | atención de consultas agrupadas |
| multi-head latent attention | attention latente multi-têtes | atención latente multicabeza |
| gated attention / gated MLP | attention à porte / MLP à porte | atención con compuerta / MLP con compuerta |
| attention sink | attention sink (puits d'attention) | attention sink (sumidero de atención) |
| rotary positions | positions rotatives | posiciones rotatorias |
| speed run | concours de vitesse (speed run) | carrera de velocidad (speed run) |
| capstone | projet final | proyecto final |
| logit lens / tuned lens | logit lens / tuned lens | logit lens / tuned lens |
| decision layer | couche de décision | capa de decisión |
| output head / LM head | tête de sortie / tête LM | cabeza de salida / cabeza LM |
| tied (weights) | partagés | compartidos |
| hidden state | état caché | estado oculto |
| greedy decoding | décodage glouton (« greedy » once, in brackets) | decodificación voraz ("greedy" once, in brackets) |
| top-p, min-p, top-k | top-p, min-p, top-k | top-p, min-p, top-k |
| sampler | échantillonneur | muestreador |
| special token | token spécial | token especial |
| instruct model (tuned to follow instructions) | modèle instruct | modelo instruct |
| causal LM | modèle de langage causal | modelo de lenguaje causal |
| zero-shot | zero-shot (sans exemple) | zero-shot (sin ejemplos) |
| wrapper (around a chat, a model) | enveloppe | envoltorio |
| nearest neighbour | plus proche voisin | vecino más cercano |
| supervised fine-tuning (SFT) | fine-tuning supervisé (SFT) | fine-tuning supervisado (SFT) |
| low rank / intrinsic rank | rang faible / rang intrinsèque | rango bajo / rango intrínseco |
| singular value | valeur singulière | valor singular |
| frozen (weights) | gelé | congelado |
| held-out loss | perte sur les données mises de côté | pérdida con datos reservados |
| to mask | masquer | enmascarar |
| system prompt | prompt système | prompt de sistema |
| half precision | demi-précision | media precisión |
| padding | padding (remplissage) | padding (relleno) |
| throughput (tokens per second) | débit | velocidad |
| preference alignment | alignement sur les préférences | alineación con preferencias |
| reward model | modèle de récompense | modelo de recompensa |
| policy gradient | gradient de politique | gradiente de política |
| deliverable | livrable | entregable |
| prefill / decode | préremplissage / décodage | prellenado / decodificación |
| perplexity | perplexité | perplejidad |
| parity test | test de parité | prueba de paridad |
| multiply-add | multiplication-addition | multiplicación con suma |
| bandwidth-bound / compute-bound | limité par la bande passante / par le calcul | limitado por el ancho de banda / por el cómputo |
| post-training quantization | quantification après entraînement | cuantización posterior al entrenamiento |
| speculative decoding / draft model | décodage spéculatif / modèle brouillon | decodificación especulativa / modelo borrador |
| norm (the layer: LayerNorm, RMSNorm, "the final norm") | normalisation | normalización (never « norme » / "norma": that is a vector's length) |
| trade-off | compromis | equilibrio, or say what is won and what is lost; never "compromiso" |
| layout (of a block) | disposition | disposición |
| signature deliverable | livrable phare | entregable estrella |
| inductive bias | biais inductif | sesgo inductivo |
| weight sharing | partage des poids | pesos compartidos |
| edge / blob (in an image) | contour / tache | borde / mancha |
| attention rollout | attention rollout (glossed once) | attention rollout (glossed once) |
| prior (what a model assumes before it sees data, outside Bayes' rule) | a priori | prior |
| backbone | backbone (glossed once) | backbone (glossed once) |
| linear probe | sonde linéaire | sonda lineal |
| class head | tête de classification | cabeza de clasificación |
| register tokens | tokens « registres » | tokens "registros" |
| open-vocabulary | à vocabulaire ouvert | de vocabulario abierto |
| out-of-distribution | hors distribution | fuera de distribución |
| forward process / reverse process | processus avant / processus inverse | proceso hacia delante / proceso inverso |
| closed form | forme close | forma cerrada |
| timestep / time embedding | pas de temps / embedding temporel | paso de tiempo / embedding temporal |
| vector field | champ de vecteurs | campo vectorial |
| manifold | variété | variedad |
| score (of a diffusion model) | score | score |
| ancestral sampling | échantillonnage ancestral | muestreo ancestral |
| annealed sampling | échantillonnage à température abaissée (annealed sampling) | muestreo recocido (annealed sampling) |
| scheduler (`diffusers`) / solver | scheduler / solveur | scheduler / solver |
| latent diffusion | diffusion latente | difusión latente |
| text conditioning | conditionnement par le texte | condicionamiento por texto |
| cross-attention | attention croisée | atención cruzada |
| classifier-free guidance | guidage sans classifieur (CFG) | guía sin clasificador (CFG) |
| null prompt | prompt vide | prompt vacío |
| flow matching | flow matching (appariement de flots, once) | flow matching (emparejamiento de flujos, once) |
| cosine schedule | planification cosinus | planificación coseno |
| to clip (an image's values) | écrêter | recortar los valores ("recortar la imagen" is to crop it) |
| masked diffusion | diffusion masquée | difusión enmascarada |
| to unmask / unmasking | démasquer / démasquage | desenmascarar / desenmascarado |
| remasking / low-confidence remasking | remasquage / remasquage des moins sûres | reenmascarado / reenmascarado de baja confianza |
| block diffusion | diffusion par blocs | difusión por bloques |
| autoregressive twin | jumeau autorégressif | gemelo autorregresivo |
| bound (on a likelihood) | borne | cota |
| negative log-likelihood (NLL) | log-vraisemblance négative (NLL) | log-verosimilitud negativa (NLL) |
| reveal rule; confidence rule / random rule | règle de révélation ; règle de confiance / règle aléatoire | regla de revelado; regla por confianza / regla al azar |
| word score / judge NLL | score de mots / NLL du juge | puntuación de palabras / NLL del juez |
| data-repeat test | test de répétition des données | prueba de los datos repetidos |
| crossover (two curves) | croisement | cruce |
| carry-over | report (carry-over) | arrastre (carry-over) |
| wall time, wall-clock time | temps écoulé | tiempo transcurrido |
| laptop guard (the scripts' limits on a laptop) | garde-fou du portable | protección del portátil |
| expectation (written down before a run): met / missed | prévision : tenue / manquée | expectativa: cumplida / fallida |
| step (of an LLM agent: one model call and what it does with it) | étape (not « pas ») | paso |
| hand-rolled | écrit à la main | escrito a mano |
| tool call / function-calling | appel d'outil / appel de fonctions | llamada a herramienta / llamada a funciones |
| code-as-action | code comme action | código como acción |
| transcript / trace (of an agent) | transcription / trace | transcripción / traza |
| format drift | dérive du format | deriva del formato |
| looping (the failure) / over-acting | boucle sans fin / excès d'action | bucle sin fin / exceso de acción |
| multi-hop | à plusieurs sauts | de varios saltos |
| constrained decoding | décodage contraint | decodificación restringida |
| prompt injection | injection de prompt | inyección de prompt |
| success rate | taux de réussite | tasa de éxito |
| knowledge base | base de connaissances | base de conocimiento |
| untrusted (input, code) | non fiable | que no es de confianza (never "no fiable": that is unreliable) |
| to report (a result) | rapporter | reportar |
| to tokenize | tokeniser | tokenizar |
| bean (the dataset's plant) | haricot | frijol (judía, once) |
| mini-lab | mini-labo | minilaboratorio |
| B, M (a count of parameters or tokens, in prose) | milliards, millions (« 8 milliards de paramètres ») | mil millones, millones |
| whole split | jeu d'entraînement entier | conjunto de entrenamiento entero |
| reveal schedule | calendrier de révélation | calendario de revelado |
| forward hook / pre-hook | forward hook (hook de passe avant, once) / pré-hook | forward hook / pre-hook |
| pole (of a neuron) | pôle | polo |
| wiring | câblage | cableado |
| a write (into the residual stream) | écriture | escritura |
| feeder / reader (neurons) | source (feeder) / lecteur | neurona que alimenta / lector |
| primer (a token that sets a neuron's gate) | amorce (primer) | cebador (primer) |
| gate input / up input (of a gated MLP) | entrée gate / entrée up | entrada gate / entrada up |
| gate (what opens or closes, in a gated MLP) | porte | compuerta |
| gate (of a TopK dictionary) | porte | compuerta |
| lane (gate or up) | voie | vía |
| clean run / corrupt run | exécution propre / exécution corrompue | ejecución limpia / ejecución corrupta |
| to fire (a neuron, a latent) | s'activer | activarse |
| plateau | plateau | meseta |
| random-weight control, random copy | témoin à poids aléatoires, copie aléatoire | control con pesos aleatorios, copia aleatoria |
| untrained copy | copie non entraînée | copia sin entrenar |
| shuffled labels | étiquettes mélangées | etiquetas barajadas |
| majority class | classe majoritaire | clase mayoritaria |
| bag of words | sac de mots | bolsa de palabras |
| mixture of experts | mélange d'experts | mezcla de expertos |
| labeller | étiqueteur | etiquetador |
| first-order estimate | estimation au premier ordre | estimación de primer orden |
| sparse dictionary | dictionnaire parcimonieux | diccionario disperso |
| sparse probing | sondage parcimonieux (sparse probing) | sondas dispersas (sparse probing) |
| causal tracing | traçage causal (causal tracing) | rastreo causal (causal tracing) |
| row group (Parquet) | groupe de lignes (row group) | grupo de filas (row group) |
| peak memory | pic de mémoire | pico de memoria |
| latent (a dictionary's unit) | un latent | un latente |
| dead latent / alive latent | latent mort / latent vivant | latente muerto / latente vivo |
| resampling (of dead latents) | réinitialisation | reinicialización |
| variance explained / unexplained variance | variance expliquée / variance non expliquée | varianza explicada / varianza sin explicar |
| loss gap closed | écart de perte comblé | brecha de pérdida cerrada |
| rebuild / to splice in | reconstruction / insérer | reconstrucción / insertar |
| steering vector | vecteur de pilotage | vector de direccionamiento |
| output kept | sortie conservée | salida conservada |
| exchange rate (between two knobs) | taux de change | tasa de cambio |
| GELU null | témoin nul GELU | control nulo GELU |
| crosstalk | interférences | interferencia |
| ablation / mean-ablated | ablation / ablation par la moyenne | ablación / ablación con la media |
| bar (a threshold set before the run) | seuil | criterio |
| bar (a level to beat: "a low bar") | barre | listón |
| persona vectors | vecteurs de persona | vectores de persona |
| feature absorption | feature absorption (glossed once) | feature absorption (glossed once) |
| toy (model, setting) | jouet | de juguete |
| sentiment scorer | évaluateur de sentiment | evaluador de sentimiento |
| ground truth, known truth | vérité connue | verdad conocida |
| testbed | banc d'essai | banco de ensayo |
| attribution graph | graphe d'attribution | grafo de atribución |
| faithfulness | fidélité | fidelidad |
| auto-interp | auto-interprétation (auto-interp) | autointerpretación (auto-interp) |
| balanced accuracy | exactitude équilibrée | exactitud equilibrada |
| token R² | R² par token | R² por token |
| seed agreement / seed spread | accord entre graines / dispersion entre graines | acuerdo entre semillas / variación entre semillas |
| chunk (of a run) | morceau | tramo |
| expectation met / missed / half met | prévision tenue / manquée / à moitié tenue | expectativa cumplida / fallida / cumplida a medias |
| recovered (a planted feature) | retrouvé | recuperado |
| feature visualisation | visualisation de caractéristiques | visualización de características |
| render (an image made by optimisation) | rendu | render |
| rank (among neighbours) | rang | puesto |
| pooled standard deviation | écart type combiné | desviación estándar combinada |
| channel | canal | canal |
| ridge regression | régression ridge | regresión ridge |
| breadth-first search | parcours en largeur | búsqueda en anchura |
| tile world / tile / cell | monde fait de cases / case | mundo de casillas / casilla |
| arena | arène | arena |
| frame (of a video) | image | fotograma |
| EMA target encoder | encodeur cible EMA | codificador objetivo EMA |
| vision backbone | modèle de vision de base (backbone) | modelo de visión base (backbone) |
| standard deviation | écart type | desviación estándar |
| move (of an agent on a grid) | déplacement | movimiento |
| flat drawings | dessins plats | dibujos planos |
| circuit tracing | traçage de circuits (circuit tracing) | rastreo de circuitos (circuit tracing) |
| Hessian | hessienne | hessiano |
| top eigenvalue | plus grande valeur propre | mayor valor propio |
| Hessian-vector product | produit hessienne-vecteur | producto hessiano-vector |
| power iteration | méthode de la puissance itérée | iteración de potencias |
| slice (of a loss surface) | coupe | corte |
| filter-normalised | normalisé par filtre | normalizado por filtro |
| curvature | courbure | curvatura |
| weight norm (the weights' length) | norme des poids | norma de los pesos |
| sweep (of learning rates) | balayage | barrido |
| warmup + cosine | warmup + cosinus | warmup + coseno |
| toy loss | perte jouet | pérdida de juguete |
| tilted bowl | cuvette inclinée | cuenco inclinado |
| full-batch | sur le jeu d'entraînement entier à chaque pas | con el conjunto completo como lote |
| to grok | grokker | hacer grokking |
| softmax collapse | effondrement du softmax | colapso del softmax |
| evaluation schedule | calendrier d'évaluation | calendario de evaluación |
| laptop budget | budget du portable | presupuesto del portátil |
| linear region | région linéaire | región lineal |
| intrinsic dimension (ID) | dimension intrinsèque (ID) | dimensión intrínseca (ID) |
| linear CKA | la CKA linéaire | la CKA lineal |
| PCA / MLE (the estimator) | la PCA / le MLE | la PCA / el MLE |
| curved cube | cube courbé | cubo curvado |
| count (of regions) | décompte | recuento |
| width (of a layer) | largeur | anchura |
| pre-activation | pré-activation | preactivación |
| at init | à l'initialisation | en la inicialización |
| linear map | application linéaire | aplicación lineal |
| midpoint | point milieu | punto medio |
| best neuron match | meilleure correspondance de neurones | mejor pareja de neuronas |
| debiased | débiaisé | sin sesgo |
| floor / ceiling (of a score) | plancher / plafond | suelo / techo |
| meter (of memory, of collapse) | jauge | medidor |
| normalised std | écart type normalisé | desviación estándar normalizada |
| effective rank | rang effectif | rango efectivo |
| spread (of values, of latents) | dispersion | dispersión (say of what: "dispersión" is also sparsity) |
| guard (against collapse) | parade | defensa |
| cheap way out | échappatoire facile | salida fácil |
| dimensional collapse | effondrement dimensionnel | colapso dimensional |
| masked reconstruction | reconstruction masquée | reconstrucción enmascarada |
| projection head | tête de projection | cabeza de proyección |
| view (of an image) | vue | vista |
| cell (of a feature map) | cellule | celda |
| variance hinge | charnière de variance | bisagra de varianza |
| self-distillation | auto-distillation | autodestilación |
| Gram anchoring | Gram anchoring (ancrage de Gram) | Gram anchoring (anclaje de Gram) |
| arm (of an experiment) | bras | brazo |
| forgetting | oubli | olvido |
| replay | replay | replay (repetición, once) |
| start model | modèle de départ | modelo de partida |
| forward KL | KL directe (forward KL) | KL directa (forward KL) |
| loss of plasticity | perte de plasticité | pérdida de plasticidad |
| online accuracy | exactitude en ligne | exactitud en línea |
| dead unit | unité morte | unidad muerta |
| plain SGD / plain backprop | SGD simple / rétropropagation ordinaire | SGD simple / retropropagación simple |
| gradient checkpointing | gradient checkpointing (glossed once) | gradient checkpointing (glossed once) |
| micro-batch | micro-lot | microlote |
| optimiser state | état de l'optimiseur | estado del optimizador |
| gold answer | réponse de référence | respuesta de referencia |
| matched (gain, score) | à gain égal, à score égal | con la misma ganancia, con la misma puntuación |
| Spearman rank correlation | corrélation de rang de Spearman | correlación de rangos de Spearman |
| met narrowly | tenue de justesse | cumplida por poco |
| gain | gain | ganancia |
| worked solution | solution détaillée | solución desarrollada |
| pilot, trial run / follow-up run | essai pilote / exécution de suivi | ejecución piloto / ejecución de seguimiento |
| predictive coding | codage prédictif | codificación predictiva |
| settling, to settle / energy (predictive coding) | stabilisation, se stabiliser / énergie | asentamiento, asentarse / energía |
| kept activations | activations gardées | activaciones guardadas |
| live tensors | tenseurs vivants | tensores vivos |
| zeroth-order | d'ordre zéro | de orden cero |
| goodness (forward-forward) | goodness (« qualité », once) | goodness ("bondad", once) |
| weight perturbation | perturbation des poids | perturbación de los pesos |
| local rule / forward-only rule | règle locale / règle qui n'utilise que la passe avant | regla local / regla que solo va hacia delante |
| drift (of weights) | dérive | deriva |
| bill (of memory) | facture | factura |
| Metal driver | pilote Metal | driver de Metal |
| MiB, KB | Mio, Ko (prose and hand-made tables) | MiB, KB |
| range (of values) | intervalle | intervalo ("rango" is rank) |
| to rank (methods) / ranking | classer / classement | ordenar de mejor a peor / ranking (never "clasificar") |
| picture (a common account of something) | idée | explicación (never « image » / "imagen" near a figure) |
| running average | moyenne glissante | media móvil |
| scatter plot | nuage de points | diagrama de dispersión |
| colour jitter | variation aléatoire des couleurs | variación aleatoria del color |
| chosen / rejected (reply) | préférée / rejetée | elegida / rechazada |
| reward head | tête de récompense | cabeza de recompensa |
| implicit reward | récompense implicite | recompensa implícita |
| judge | juge | juez |
| item (Bradley-Terry) | objet | elemento |
| log-ratio / log-probability | log-rapport / log-probabilité | log-cociente / log-probabilidad |
| length bias | biais de longueur | sesgo de longitud |
| likelihood displacement | likelihood displacement (déplacement de la vraisemblance, once) | likelihood displacement (desplazamiento de la verosimilitud, once) |
| reward hacking | reward hacking (détournement de la récompense, once) | reward hacking (explotar la recompensa, once) |
| KL penalty | pénalité KL | penalización KL |
| tie (equal ratings) | égalité | empate |
| fold (cross-validation) | pli (fold) | partición (fold) |
| grid (of values tried, of runs) | grille | rejilla |
| single-turn | à un seul tour | de un solo turno |
| early stop (of a forward pass, not early stopping) | arrêt en cours de route | parada anticipada |
| recurrent network / recurrence / linear recurrence | réseau récurrent / récurrence / récurrence linéaire | red recurrente / recurrencia / recurrencia lineal |
| state (of a recurrence) | état | estado |
| state-space model (SSM) | modèle à espace d'états (SSM) | modelo de espacio de estados (SSM) |
| selective | sélectif | selectivo |
| decay (of a state, of a write rule) | décroissance | decaimiento |
| update gate (GRU) | porte de mise à jour | compuerta de actualización |
| sliding window | fenêtre glissante | ventana deslizante |
| rolling buffer / rolling cache | tampon circulaire / cache circulaire | búfer circular / caché circular |
| reach (of a stack of layers) | portée | alcance |
| stack (of layers) | empilement | pila |
| banded | en bandes | en bandas |
| chunk (of tokens) / chunked | morceau / par morceaux | fragmento / por fragmentos |
| local layer / global layer | couche locale / couche globale | capa local / capa global |
| copy task | tâche de copie | tarea de copia |
| state tracking | suivi d'état | seguimiento de estado |
| fallback loop | boucle de repli | bucle de reserva |
| head start | longueur d'avance | ventaja inicial |
| zero-order hold | bloqueur d'ordre zéro | retenedor de orden cero |
| record (in the architecture explorer) | fiche | ficha |
| review (of a lesson) | relecture | repaso |
| chance level, at chance | niveau du hasard, au niveau du hasard | nivel del azar, en el nivel del azar |
| yardstick | repère | vara de medir |
| Grades (of the expectations): Right / Wrong | Bilan des prévisions : Tenue / Manquée | Balance de las expectativas: Cumplida / Fallida |
| pre-registered, registered (an expectation, a comparison, a run decided before the result) | fixé d'avance | fijado de antemano |
| delta rule / gated delta rule | règle delta / règle delta à porte | regla delta / regla delta con compuerta |
| associative recall | rappel associatif | recuerdo asociativo |
| to recall, recall (what a memory gives back; not the metric) | retenir, rappel | recordar, recuerdo |
| key-value pair | paire clé-valeur | par clave-valor |
| linear attention | attention linéaire | atención lineal |
| mixer | mélangeur (mixer) | mezclador (mixer) |
| triangular solve / forward substitution | résolution triangulaire / substitution avant | resolución triangular / sustitución hacia delante |
| write strength | force d'écriture | fuerza de escritura |
| to overwrite | écraser | sobrescribir |
| correlated keys | clés corrélées | claves correlacionadas |
| hybrid | hybride | híbrido |
| pass code | code d'accès | código de acceso |
| buffer cache | cache de tampons | caché de búfer |
| curriculum | curriculum | currículo |
| power law / exponent | loi de puissance / exposant | ley de potencia / exponente |
| compute / compute budget | calcul / budget de calcul | cómputo / presupuesto de cómputo |
| compute-optimal (size) | (taille) optimale à calcul donné | (tamaño) óptimo en cómputo |
| fitter | fonction d'ajustement | función de ajuste |
| noise band | bande de bruit | banda de ruido |
| frontier / staircase / hand-over | frontière / escalier / passage de relais | frontera / escalera / relevo |
| cooldown | cooldown (refroidissement, once) | cooldown (enfriamiento, once) |
| router / routing | routeur / routage | enrutador / enrutamiento |
| total parameters / active parameters | paramètres totaux / paramètres actifs | parámetros totales / parámetros activos |
| shared expert / fine-grained expert | expert partagé / expert à grain fin | experto compartido / experto de grano fino |
| balancing loss, term, bias | perte, terme, biais d'équilibrage | pérdida, término, sesgo de equilibrio |
| load balance | équilibre de charge | equilibrio de carga |
| dispatch | répartition (dispatch) | despacho (dispatch) |
| slot / fair share | place / part équitable | plaza / parte justa |
| trillion | mille milliards (10¹²) | billón (10¹², given each time) |
| guess (a network's) | prédiction | predicción |
| implied weights | poids implicites | pesos implícitos |
| coin-flip labels | étiquettes à pile ou face | etiquetas al azar (a cara o cruz, once) |
| minimum-norm | de norme minimale | de norma mínima |
| induction head | tête d'induction | cabeza de inducción |
| fixed pool | réserve fixe | reserva fija |
| MSE | MSE (erreur quadratique moyenne, once) | MSE (error cuadrático medio, once) |
| instruction tuning | entraînement à suivre des instructions | ajuste con instrucciones |
| The library way (a lesson's section) | À la manière des bibliothèques | Al estilo de la biblioteca |
| X the library way (DPO the library way) | X à la manière des bibliothèques | X al estilo de la biblioteca |
| alone (a term, a guard, by itself) | à lui seul | por sí solo (not bare "solo") |
| shell (of a model, of a block: what stays the same around the part that changes) | enveloppe | armazón |
| overwriting | écrasement | sobrescritura |
| recall task | tâche de rappel | tarea de recuerdo |
| side by side | côte à côte | lado a lado |
| review (a second look at an experiment) | relecture | revisión |
| proxy reward | récompense approchée | recompensa aproximada |
| k-NN, k nearest neighbours | k plus proches voisins | k vecinos más cercanos |
| episode | épisode | episodio |
| return (the sum of rewards) | retour | retorno |
| discount factor | facteur d'actualisation | factor de descuento |
| value / value function | valeur / fonction de valeur | valor / función de valor |
| advantage | avantage | ventaja |
| actor / critic | acteur / critique | actor / crítico |
| bandit | bandit | bandido (bandit, once) |
| ε-greedy | ε-glouton (ε-greedy, once) | ε-voraz (ε-greedy, once) |
| entropy bonus | bonus d'entropie | bonificación de entropía |
| trajectory | trajectoire | trayectoria |
| planner | planificateur | planificador |
| imagined (a rollout, a trajectory the model predicts) | imaginé | imaginado |
| environment (of an agent) | environnement | entorno |
| PPO, GRPO, REINFORCE, Q-learning, CEM, MPC | unchanged | unchanged |
| scorer (a fixed program that scores an answer) | évaluateur | evaluador |
| task model | modèle de tâche | modelo de tarea |
| X-style (TextGrad-style) | style X (style TextGrad) | al estilo de X (short labels: estilo X) |
| text gradient | gradient en texte | gradiente en texto |
| critique / edit (of a prompt) | critique / révision | crítica / edición |
| Pareto front / Pareto set | front de Pareto / ensemble de Pareto | frente de Pareto / conjunto de Pareto |
| reflective mutation | mutation réflexive | mutación reflexiva |
| mutation / to mutate (a candidate) | mutation / muter | mutación / mutar |
| parent / child / pool (of candidates) | parent / enfant / réserve | padre / hijo / reserva |
| hill climbing | montée de colline (hill climbing, once) | ascenso de colinas (hill climbing, once) |
| beam search | recherche en faisceau (beam search, once) | búsqueda en haz (beam search, once) |
| random walk | marche aléatoire | paseo aleatorio |
| exact sign test | test des signes exact | prueba exacta de los signos |
| winner's curse | malédiction du vainqueur | maldición del ganador |
| Bonferroni correction | correction de Bonferroni | corrección de Bonferroni |
| best-so-far curve | courbe du meilleur score jusque-là | curva de la mejor puntuación hasta el momento |
| label mix | répartition des étiquettes | reparto de las etiquetas |
| run log | journal d'exécution | registro de ejecución |
| rewording | reformulation | reformulación |
| typed signature (DSPy) | signature typée | firma con tipos |
| at test time | au moment du test | en tiempo de prueba |
| chain of thought | chaîne de pensée | cadena de pensamiento |
| self-consistency | autocohérence | autoconsistencia |
| best-of-n | best-of-n (garder la meilleure de n, once) | best-of-n (quedarse con la mejor de n, once) |
| vote / majority vote / weighted vote | vote / vote majoritaire / vote pondéré | voto / voto mayoritario / voto ponderado |
| grader / grade | correcteur / note | calificador / calificación |
| verifier | vérificateur | verificador |
| thinking mode | mode de réflexion | modo de pensamiento |
| worked example | exemple résolu | ejemplo resuelto |
| answer only (a condition) | réponse seule | solo respuesta |
| token cap | plafond de tokens | tope de tokens |
| log-odds | log-odds (glossed once) | log-odds (glossed once) |
| coverage | couverture | cobertura |
| sign test | test des signes | prueba de los signos |
| budget forcing | budget forcé | presupuesto forzado |
| answer reader | lecteur de réponses | lector de respuestas |
| retriever | retriever (glossed once) | retriever (glossed once) |
| reader (the model that answers, in RAG) | lecteur | lector |
| gold paragraph | paragraphe de référence | párrafo de referencia |
| inverted index | index inversé | índice invertido |
| recall@k | rappel@k | recall@k (exhaustividad en k, once) |
| exact match (EM) | correspondance exacte | coincidencia exacta |
| mean pooling | mean pooling (glossed once) | mean pooling (glossed once) |
| mean reciprocal rank | rang réciproque moyen | rango recíproco medio |
| tf saturation | saturation du tf | saturación del tf |
| length normalisation | normalisation par la longueur | normalización por longitud |
| stemming | racinisation | stemming (reducción a la raíz, once) |
| stop words | mots vides | palabras vacías |
| crowd workers | annotateurs recrutés en ligne | anotadores contratados en línea |
| context window | fenêtre de contexte | ventana de contexto |
| running summary | résumé tenu à jour | resumen continuo |
| retrieval store | base de récupération | almacén de recuperación |
| dense (vectors, retriever) | dense | denso |
| to rerank | reclasser | reordenar |
| teacher / student (distillation) | professeur / élève | maestro / alumno |
| fake quantisation | quantification simulée (fake quantisation, once) | cuantización simulada (fake quantisation, once) |
| magnitude pruning | élagage par magnitude | poda por magnitud |
| per row / group of 64 | par ligne / groupe de 64 | por fila / grupo de 64 |
| per token / per channel | par token / par canal | por token / por canal |
| affine rule, scale and bias | règle affine, échelle et biais | regla afín, escala y sesgo |
| quantiser / to dequantise | quantificateur / déquantifier | cuantizador / decuantizar |
| sparse format | format creux (sparse, once) | formato disperso (sparse, once) |
| untouched model | modèle intact | modelo intacto |
| known-answer check | vérification à réponse connue | comprobación con respuesta conocida |
| bit-identical | identique au bit près | idéntico bit a bit |
| warm-up run | exécution de chauffe | ejecución de calentamiento |
| reverse KL | KL inverse (reverse KL, once) | KL inversa (reverse KL, once) |
| soft term (of a distillation loss) | terme souple | término suave |
| outlier (a weight, an activation far from the rest) | valeur extrême | valor atípico |
| ternary | ternaire | ternario |
| trained in (low-bit weights) | dès l'entraînement | desde el entrenamiento |
| a float model, a rounded float | un modèle flottant, un flottant arrondi | un modelo float, un float redondeado |
| straight-through estimator | estimateur straight-through (« tout droit à travers », once) | estimador straight-through ("de paso directo", once) |
| latent weight | poids latent | peso latente |
| code (a ternary weight's value) | code | código |
| cast (to bf16) | conversion (en bf16) | conversión (a bf16) |
| tune half / report half | moitié de réglage (« tune ») / moitié de mesure (« report ») | mitad de ajuste (tune) / mitad de medición (report) |
| matched size | à taille égale | con el mismo tamaño |
| cliff (where quality falls at once) | falaise | precipicio |
| rotation / Hadamard matrix | rotation / matrice de Hadamard | rotación / matriz de Hadamard |
| key/value head (`kv_heads`, a head that holds keys and values) | tête clé/valeur | cabeza de clave/valor |
| bit for bit | bit pour bit | bit a bit |
| store (of text, outside the model) | base | almacén |
| to fetch (a file) | télécharger | descargar |
| self-grader | correcteur qui note ses propres réponses (never « autocorrecteur ») | calificador que puntúa sus propias respuestas |
| feedback (to an optimiser) | retour | comentarios |
| step (of an environment in RL: one tick of time) | pas | paso |
| goal (of an agent) / goal image / goal offset | but / image but / décalage vers le but | meta / imagen meta / desplazamiento hasta la meta |
| grid world | monde en grille | mundo en cuadrícula |
| free cell | case libre | casilla libre |
| walk distance | distance de marche | distancia de camino |
| Manhattan distance | distance de Manhattan | distancia de Manhattan |
| to replan | replanifier | replanificar |
| model-predictive control (MPC) | commande prédictive (MPC) | control predictivo por modelo (MPC) |
| tree search | recherche arborescente | búsqueda en árbol |
| inverse dynamics | dynamique inverse | dinámica inversa |
| temporal smoothness | régularité temporelle | suavidad temporal |
| action-conditioned | conditionné par l'action | condicionado por la acción |
| cosine ramp | rampe cosinus | rampa coseno |
| position paper | article de position | artículo de posición |
| noisy expert | expert bruité | experto con ruido |
| elite (CEM) | candidat d'élite | candidato de élite |
| to refit | réajuster | reajustar |
| cold start / warm start | départ à froid / départ à chaud | arranque en frío / arranque en caliente |
| waypoint / subgoal | point de passage / sous-but | punto de paso / submeta |
| projector | projecteur | proyector |
| smoke test | test rapide de bon fonctionnement (smoke test, once) | prueba rápida de funcionamiento (smoke test, once) |
| to clip (a value, a step, a move) | écrêter | recortar |
| clip fraction / clipped objective / clipped step | fraction écrêtée (clip fraction, once) / objectif écrêté / pas écrêté | fracción recortada (clip fraction, once) / objetivo recortado / paso recortado |
| pull (of a bandit's arm) | tirage | tirada |
| draw (from a belief) | valeur échantillonnée | muestra |
| Thompson sampling | échantillonnage de Thompson | muestreo de Thompson |
| slot machine | machine à sous | máquina tragamonedas |
| regret | regret | regret (arrepentimiento, once) |
| pole / cart / track (CartPole) | perche / chariot / rail | barra / carro / riel |
| push (on a cart, on a reply's probability) | poussée | empuje |
| greedy policy / greedy path | politique gloutonne / chemin glouton | política voraz / camino voraz |
| value iteration | itération sur les valeurs | iteración de valores |
| value network | réseau de valeur | red de valor |
| worked / direct (a style of reply) | détaillé / direct | desarrollado / directo |
| coin-flip rewards | récompenses à pile ou face | recompensas a cara o cruz |
| random-reward control | témoin à récompenses aléatoires | control con recompensas aleatorias |
| unbiased estimate | estimation sans biais | estimación insesgada |
| narrowing (of what a policy samples) | resserrement | estrechamiento |
| evolve set / shift set | jeu d'évolution / jeu décalé | conjunto de evolución / conjunto desplazado (shift, once) |
| island / program database | île / base de programmes | isla / base de programas |
| to dedupe / exact repeat | dédoublonner / répétition exacte | descartar duplicados / repetición exacta |
| selection pressure | pression de sélection | presión de selección |
| lower bound | borne inférieure | cota inferior |
| bin packing / bin / item / packer | rangement en boîtes (bin packing, once) / boîte / objet / programme de rangement | empaquetado en contenedores (bin packing, once) / contenedor / objeto / empaquetador |
| first fit / best fit | unchanged, glossed once | unchanged, glossed once |
| screen (of a sandbox: what it lets through) | filtre | filtro |
| kept program | programme gardé | programa conservado |
| overflow | débordement | desbordamiento |
| agent harness | harnais d'agent (le code autour du modèle, once) | harness (el código que rodea al modelo, once) |
| threshold unit | unité à seuil | unidad de umbral |
| logic gate | porte logique | puerta lógica |
| normal equations | équations normales | ecuaciones normales |
| residual (of a fit) | résidu | residuo |
| column space / projection | espace des colonnes / projection | espacio de columnas / proyección |
| convex hull | enveloppe convexe | envolvente convexa |
| separator | séparateur | separador |
| intercept | ordonnée à l'origine | ordenada en el origen |
| stability edge | limite de stabilité | límite de estabilidad |
| edge of stability (the named effect) | edge of stability (« le bord de la stabilité », once) | edge of stability ("el borde de la estabilidad", once) |
| pocket algorithm | algorithme pocket (« de la poche », once) | algoritmo pocket ("del bolsillo", once) |
| support-vector machine (SVM) / support vector | machine à vecteurs de support (la SVM) / vecteur de support | máquina de vectores de soporte (la SVM) / vector de soporte |
| allocator | allocateur | asignador de memoria |
| posterior / prior | probabilité a posteriori / probabilité a priori | probabilidad a posteriori (la posterior) / probabilidad a priori (la prior) |
| odds / prior odds / posterior odds | cote / cote a priori / cote a posteriori | odds (glossed once) / odds previas / odds posteriores |
| likelihood ratio | rapport de vraisemblance | cociente de verosimilitudes |
| evidence (Bayes' rule) | évidence | evidencia |
| base rate / prevalence / sensitivity | taux de base / prévalence / sensibilité | tasa base / prevalencia / sensibilidad |
| naive Bayes | Bayes naïf | naive Bayes ("ingenuo", once) |
| misspecified | mal spécifié | mal especificado |
| shrinkage | shrinkage (rétrécissement, once) | shrinkage (contracción, once) |
| Bayes error | erreur de Bayes | error de Bayes |
| consistent (an estimator) | consistant | consistente |
| deflation | déflation | deflación |
| principal component | composante principale | componente principal (feminine: la componente) |
| eigenpair / eigenimage | paire propre / image propre | par propio / imagen propia |
| randomized SVD | SVD aléatoire | SVD aleatorizada |
| k-means | k-means (les k-moyennes, once) | k-means (k-medias, once) |
| start (of k-means) / stuck | départ / bloqué | arranque / atascado |
| pass (over the data) | passe | pasada |
| curse of dimensionality | fléau de la dimension | maldición de la dimensionalidad |
| codebook | dictionnaire (codebook, once) | libro de códigos (codebook, once) |
| preprint | prépublication | preprint |
| kernel trick | astuce du noyau | truco del núcleo |
| hard margin / soft margin | marge dure / marge souple | margen duro / margen blando |
| complementary slackness | condition de complémentarité | holgura complementaria |
| feasible set / box constraint | ensemble admissible / contrainte de boîte | conjunto factible / restricción de caja |
| projected gradient ascent | montée de gradient projetée | ascenso de gradiente proyectado |
| bisection | dichotomie | bisección |
| Hopfield network / Hebbian rule | réseau de Hopfield / règle de Hebb | red de Hopfield / regla de Hebb |
| pattern (stored in a memory) | motif | patrón |
| overlap (of two patterns) | recouvrement | solapamiento |
| load (of a memory) | charge | carga |
| double descent | double descente | doble descenso |
| interpolation threshold / interpolant | seuil d'interpolation / interpolant | umbral de interpolación / interpolante |
| sweet spot | point optimal | punto óptimo |
| implicit bias | biais implicite | sesgo implícito |
| spectral norm / max norm | norme spectrale / norme max | norma espectral / norma del máximo |
| theorem / lemma / statement | théorème / lemme / énoncé | teorema / lema / enunciado |
| to prove / proof | démontrer / preuve | demostrar / demostración |
| proof assistant / prover | assistant de preuve / démonstrateur | asistente de demostración / demostrador |
| tactic | tactique | táctica |
| goal / goal state (in Lean) | but / état du but | objetivo / estado del objetivo |
| hypothesis / term / type / axiom | hypothèse / terme / type / axiome | hipótesis / término / tipo / axioma |
| induction / induction hypothesis | récurrence / hypothèse de récurrence | inducción / hipótesis de inducción |
| propositions as types | les propositions comme types | las proposiciones como tipos |
| type checker | vérificateur de types | comprobador de tipos |
| `sorry` (Lean) | unchanged | unchanged |
| core Lean | Lean de base | Lean básico |
| toolchain | toolchain | toolchain |
| plain language (against formal) | langage courant | lenguaje corriente |
| autoformalisation | autoformalisation | autoformalización |
| blueprint (of a proof) | blueprint (plan de preuve, once) | blueprint (plano de la demostración, once) |
| swarm (of agents) | essaim | enjambre |
| ready lemma / ready front | lemme prêt / front prêt (ready front, once) | lema listo / frente de lemas listos (then "frente") |
| claim board | tableau d'attribution (claim board, once) | tablero de asignaciones (claim board, once) |
| round / agent-step / half time (the swarm model) | tour / étape d'agent / mi-parcours | ronda / paso de agente / tiempo hasta la mitad |
| stock-and-flow model | modèle à stocks et flux | modelo de stocks y flujos |
| reinforcing loop / balancing loop | boucle de renforcement / boucle d'équilibrage | bucle de refuerzo / bucle de equilibrio |
| floor (the lowest a score can go; an arm with no model) | plancher | suelo |
| escape (a wrong proof the checker lets through) | évasion | fuga |
| merge queue / worker / reviewer | file de fusion / exécutant / relecteur | cola de fusión / trabajador / revisor |
| lax / strict (a judge) | laxiste / sévère | laxo / estricto |
| timeout | délai dépassé | tiempo agotado |
| audit | audit | auditoría |
| bracket (two bounds around a value) | encadrement | intervalo |
| differentiable | différentiable | diferenciable |
| feature map (of a kernel, φ: a function into a feature space) | application de caractéristiques (feature map, once) | función de características (feature map, once) |
| probe (ξ, the input a memory completes) | entrée à compléter | entrada por completar |
| outer product | produit extérieur | producto exterior |
| grid (the world an agent moves in) | grille | cuadrícula (never "rejilla", which is a grid of values) |
| wall (of a grid world) | mur | muro (TwoRoom's wall: pared) |
| plane (one one-hot layer of an observation) | canal | plano |
| split (a group of test tasks) | groupe de tâches | grupo de tareas |
| strided convolution | convolution avec stride | convolución con stride |
| to tune (a setting, by trying values) | régler | afinar |
| timeout (the limit, not the event) | limite de temps | límite de tiempo |
| true-reward run | exécution à vraie récompense | ejecución con recompensa verdadera |
| carry (in an addition) | retenue | llevada |
| step function | fonction en escalier | función escalonada |
| What happened (heading) | Ce qui s'est passé | Qué pasó |
| to wipe (an island) | vider | vaciar |
| escape (of code from a sandbox) | évasion | escape |
| OS walls | murs du système | muros del sistema operativo |
| leaderboard | classement | tabla de clasificación |
| running mean (of all points so far) | moyenne cumulée | media acumulada |
| sample arm / feedback arm (lesson 36) | bras à six tirages / bras avec retour | brazo de muestras / brazo con el error de Lean |
| harness (lesson 36: the program that writes the Lean file) | notre script | el script |
| TPU-day / TPU-hour | jour-TPU / heure-TPU | día de TPU / hora de TPU |
| Collatz conjecture | conjecture de Syracuse (Collatz, once) | conjetura de Collatz |
| floor effect | effet plancher | efecto suelo |
| issue tracker / issue | gestionnaire de tickets / ticket | gestor de incidencias / incidencia |
| lock file | fichier verrou | archivo de bloqueo |
| Replay (button) | Relancer | Repetir |
| Restart (button) | Recommencer | Reiniciar |
| Select all that apply | Choisis toutes les bonnes réponses | Elige todas las que correspondan |
| Due for review | À revoir | Para repasar |
| 0 of 10 answered (a quiz's counter) | Réponses : 0 sur 10 | Respondidas: 0 de 10 |
| speedup | accélération | aceleración |
| cost model | modèle de coût | modelo de costo |
| distractor (a wrong option) | distracteur | distractor |
| unembedding | unembedding | unembedding |
| dispatch overhead, kernel-launch overhead | surcoût de lancement | sobrecarga de lanzamiento |
| mean success | réussite moyenne | éxito medio |
| exact (a quiz's tolerance label: "tolérance : aucune") | aucune | ninguna |
| see it — panel 2 (a quiz's pointer to its explorable) | regarde : panneau 2 | míralo: panel 2 |
| select all (a quiz's tag) | plusieurs réponses | varias respuestas |
| all answered (a quiz's status) | quiz terminé | cuestionario completo |
| Reset this quiz | Recommencer ce quiz | Reiniciar este cuestionario |
| Type… (a numeric question) | Tape… | Escribe… |
| accepted range (a quiz) | intervalle accepté | intervalo aceptado |
| Hover a dot, hover the chart | Survole un point, survole le graphique | Pasa el cursor sobre un punto, sobre el gráfico |
| Sweep (button) | Balayer | Recorrer |
| Run (button) | Lancer | Iniciar |
| slide (of a deck) | diapositive | diapositiva |
| knob (a setting of a page) | réglage | ajuste |
| mark (on a slider) | repère | marca |
| tick (on an axis) | trait | rayita |
| dashed (a line in a legend) | en tirets | discontinua |
| line / band (a chart's legend) | ligne / bande | línea / banda |
| whisker | moustache | bigote |
| heat map | carte de chaleur | mapa de calor |
| strip (a row of cells in a drawing) | bande | franja |
| cell (of a drawing) | case | celda |
| neuron browser, channel browser, feature browser, dictionary browser | navigateur de neurones, de canaux, de caractéristiques, de dictionnaires | explorador de neuronas, de canales, de características, de diccionarios |
| top contexts | contextes les plus forts | contextos principales |
| percentile | centile | percentil |
| smoothing | lissage | suavizado |
| in expectation | en espérance | en valor esperado |
| break-even | point d'équilibre | punto de equilibrio |
| rank (of an answer in a sorted list) | rang | puesto |
| raw score | score brut | puntuación bruta |
| hidden size | taille cachée | tamaño oculto |
| draw (of a simulation) | tirage | sorteo |
| residual (of a matrix after a low-rank fit) | résidu | residuo |
| energy (of singular values) | énergie | energía |
| raster order | ligne par ligne | fila por fila |
| translation equivariance | équivariance par translation | equivarianza a la traslación |
| permutation-equivariant | équivariant par permutation | equivariante a las permutaciones |
| DC component | composante continue | componente continua |
| bottleneck (of a UNet) | goulot d'étranglement | cuello de botella |
| train/sample mismatch | décalage entre entraînement et échantillonnage | desajuste entre entrenamiento y muestreo |
| trails (of moving points) | traces | estelas |
| over-parameterised / under-parameterised | surparamétré / sous-paramétré | sobreparametrizado / subparametrizado |
| stationarity condition | condition de stationnarité | condición de estacionariedad |
| stratified | stratifié | estratificado |
| Rayleigh quotient | quotient de Rayleigh | cociente de Rayleigh |
| iterate (noun) | itéré | iterado |
| covariance ellipse | ellipse de covariance | elipse de covarianza |
| elongation | allongement | elongación |
| running sum | somme courante (a sum kept up to date: momentum, RWKV, the residual stream); somme cumulée (a cumulative sum walked to draw a sample) | suma acumulada |
| scratch buffer | tampon de travail | búfer de trabajo |
| stop string | chaîne d'arrêt | cadena de parada |
| sliced W1 | W1 par tranches | W1 por proyecciones |
| matched std | écart type apparié | desviación estándar igualada |
| confound | facteur de confusion | factor de confusión |
| tiling | pavage | teselado |
| two moons, moons net | deux lunes, réseau des lunes | dos lunas, red de las lunas |
| sliver | lamelle | astilla |
| bigram table | table bigramme | tabla de bigramas |
| split (of a compute budget between N and D) | partage | reparto |
| bar met / missed | seuil tenu / manqué | criterio cumplido / fallido |
| split vote | vote partagé | voto dividido |
| self-grade | note du modèle | calificación del modelo |
| unlearning | désapprentissage | desaprendizaje |
| chunked form | forme par morceaux | forma por fragmentos |
| marked digit | chiffre marqué | dígito marcado |
| to flip (a code, a sign) | basculer | cambiar |
| uniform guess | prédiction uniforme | predicción uniforme |
| goal reached / goal missed | but atteint / but manqué | meta alcanzada / meta no alcanzada |
| cost shading | dégradé du coût | sombreado del costo |
| straight-line cost | coût en ligne droite | costo en línea recta |
| test mode | mode test | modo de prueba |
| length average (GRPO) | moyenne sur la longueur | promedio por longitud |
| reveal / hide the odds (bandit) | révéler / masquer les probabilités | revelar / ocultar las probabilidades |
| duplicate / crash / invalid (a candidate's status) | doublon / plantage / invalide | duplicado / fallo / no válido |
| blind sample | tirage à l'aveugle | muestra a ciegas |
| choke point | goulot d'étranglement | punto de estrangulamiento |
| olympiad | les olympiades | la olimpiada |
| dice-played run | exécution jouée aux dés | ejecución jugada con dados |
| what-if | « et si ? » | "¿y si…?" |
| design matrix | matrice de conception | matriz de diseño |
| fact sheet (of a model, in the architecture explorer) | fiche technique | ficha técnica |
| soft-capping | plafonnement souple | tope suave |
| sublayer | sous-couche | subcapa |
| indexer | indexeur | indexador |
| sparse attention | attention parcimonieuse | atención dispersa |
| sandwich norm | normalisation en sandwich | normalización en sándwich |
| draft model | modèle brouillon | modelo borrador |
| guided path (of the architecture explorer) | parcours guidé | ruta guiada |
| try it — (a quiz's pointer to its explorable) | essaie : | pruébalo: |
| accepted (before a range a quiz prints, with no tolerance label) | intervalle accepté : | intervalo aceptado: |
| machine zero | le zéro de la machine | el cero de la máquina |
| fact card (an explorable's strip of figures) | encadré des chiffres | recuadro de datos |
| mismatch (a status) | désaccord | no coincide |
| ranking loss | perte de classement | pérdida de ranking |
| spread (of a point cloud, lesson 33) | étalement | dispersión |
| editing hook | hook de modification | hook de edición |
| recovery (MMCS, a score: how much of the truth a dictionary finds again) | vérité retrouvée | recuperación |
| dotted (a line, in a legend) | en pointillés | punteada |
| seed spread (a narrow table header: max − min over the seeds, not a ±) | écart graines | dif. semillas |
| range (two estimates read as a pair, lesson 15) | fourchette | intervalo |
| gold (a narrow label on a sketch: the reference paragraph) | réf. | ref. |
| follow-up run (a later run, with the rate tuned) | exécution de suivi | seguimiento |
