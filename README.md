# Whisper STT+

Локальный провайдер распознавания речи для [Astra](https://github.com/mihailinl/AstraPlugins)
на базе whisper.cpp, настроенный под короткие голосовые команды, а не под
диктовку.

## Установка

**Релиз, собранный и аттестованный GitHub Actions:**
[последний релиз](https://github.com/Rel0d1x/whisper-stt-plus/releases/latest) →
скачать `whisper-stt-plus-<версия>-windows-x64.astraplugin` (или `linux-x64`) →
проверить и поставить как локальный файл (см. ниже) → в Astra Settings → Plugins
→ Install from file.

```bash
# необязательно, но стоит сделать перед установкой чужого/своего бандла
astra-plugin verify whisper-stt-plus-0.1.0-windows-x64.astraplugin
gh attestation verify whisper-stt-plus-0.1.0-windows-x64.astraplugin --repo Rel0d1x/whisper-stt-plus
```

Это путь **Local Install** из официальных доков (`docs/en/5-publish/local-install.md`
в [AstraPlugins](https://github.com/mihailinl/AstraPlugins)) — тир 2, без
четырёх высокорисковых прав (`send_chat_message`, `set_theme_contribution`,
`dom_access`, `client`), которых этому плагину и не нужно (капабилити только
`stt`). Полноценный путь через каталог (`get-listed`) с автообновлениями и
проверкой прав пока не пройден — см. «Статус публикации» ниже.

**Для разработки** — `astra-plugin dev .` (sideload, требует Developer Mode /
`safety.allow_unsigned_plugins` в Astra) или сборка руками, см. ниже.

## Как это решает задачу «команда или вопрос о похожем слове»

Три модуля поверх обычной обёртки над whisper.cpp:

- **`audio`** — нормализует громкость и обрезает тишину до того, как звук
  попадёт в модель (устойчивость к тихому микрофону и пустой wake-word-сессии).
- **`bias`** — подмешивает собственные командные фразы пользователя в
  decoding-промпт Whisper (модель реже ослышится на самих командах).
- **`snap`** — после распознавания сравнивает ВСЮ фразу целиком с этим же
  словарём и, если она достаточно близка к одной из команд, заменяет её на
  точное написание. Именно это отличает команду от вопроса о похожем слове:
  «поставь тайфер» (ослышка) достаточно близко к «поставь таймер» и
  исправляется, а «что такое таймер» (реальный вопрос, распознанный верно) —
  недостаточно близко к «таймер» и остаётся как есть, свободным текстом,
  который Астра дальше обработает как вопрос, а не как команду.

Плюс фильтр типичных галлюцинаций Whisper на тишине/шуме («Продолжение
следует...», «Субтитры сделал...» и т.п.) и отдельные пороги на длину речи,
громкость и схожесть — всё настраивается в `plugin.toml` → `[config]`.

## Сборка

Нужны:
- Rust 1.85+, `edition = "2024"`;
- C/C++ тулчейн (cmake + компилятор) — обязателен для сборки `whisper-rs`
  (биндинги к whisper.cpp);
- (опционально) CUDA toolkit или Vulkan SDK для `--features cuda` /
  `--features vulkan`.

```bash
cargo build --release              # с распознаванием (whisper — фича по умолчанию)
cargo build --release --no-default-features   # без whisper-rs, только логика вокруг
cargo test                          # снэппинг, фильтр галлюцинаций, аудио-препроцессинг,
                                     # тишина/дефолты конфига через Harness — без модели
```

`Cargo.toml` тянет `astra-plugin-sdk = "0.6"` с crates.io. Если версия ветки
`feat/plugin-production`, на которой собран демон, ещё не опубликована —
замените строку на путь к склонированному рядом репозиторию:

```toml
astra-plugin-sdk = { path = "AstraPlugins/astra-plugin-sdk" }
```

(репозиторий уже лежит в `./AstraPlugins` — клонирован при разработке этого
плагина).

## Модель

Плагин сам модель не скачивает — путь указывается в настройках (`Model file`)
и передаётся демоном при `SttLoad`, либо задаётся напрямую в конфиге. Нужен
GGML/GGUF файл whisper.cpp (например `ggml-medium.bin` или
`ggml-large-v3-turbo.bin`) — см. модели в репозитории
[ggerganov/whisper.cpp](https://github.com/ggerganov/whisper.cpp).

## Конфигурация — полный список см. в `plugin.toml`

Ключевые для темы «команда/вопрос»: `vocabulary` (список командных фраз,
по одной на строку) и `snap_threshold` (0–1, порог схожести для снэппинга;
1.0 полностью отключает снэппинг). Остальное — стандартные для STT вещи:
язык, GPU, потоки, beam size, температура, параметры нормализации/обрезки
тишины, фильтр галлюцинаций, интервал partial-результатов.

## Статус

Собрано и протестировано на этой машине (Rust 1.97.1, protoc 35.1, CMake
4.4.2, MSVC Build Tools 2022, LLVM 22 для `bindgen`):

- `cargo build` / `cargo build --release` — зелёные, `target\release\whisper_stt_plus.exe` собран.
- `cargo test` — 55/55 тестов проходят (юнит-тесты `audio`/`bias`/`snap` +
  Harness-тесты в `tests/reference_suite.rs`).

По пути пришлось поправить два бага:
- `whisper-rs = "0.14"` (0.14.4) падал на сборке с несовпадением размера
  `whisper_full_params` между bindgen-биндингами и собранной библиотекой —
  поднял до `"0.16"` (0.16.0), там это уже пофикшено. Заодно поменялся API:
  `WhisperState::full_n_segments()` теперь возвращает `c_int` напрямую (не
  `Result`), а `full_get_segment_text` заменён на `get_segment(i) ->
  Option<WhisperSegment>` с `.to_str_lossy()`.
- `bias::vocabulary()` дедуплицировал фразы через `eq_ignore_ascii_case`,
  который не сворачивает регистр кириллицы — «стоп» и «СТОП» считались
  разными. Заменил на сравнение через `to_lowercase()`.

Не проверялось (нужна реальная модель/GPU, которых здесь нет):
- Собственно распознавание речи `engine.rs` живой моделью — только то, что
  оно компилируется и линкуется.
- `cuda`/`vulkan` фичи — нужен соответствующий SDK для линковки.

Инструменты сборки, которых не было на машине, поставлены через `winget`:
Rustup, protoc (`Google.Protobuf`), CMake (`Kitware.CMake`), Visual Studio
Build Tools 2022 (workload `VCTools`), LLVM (`LLVM.LLVM`, даёт `libclang` для
`bindgen`). Для сборки в новом терминале нужен `LIBCLANG_PATH`, если PATH ещё
не подхватил LLVM:

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
cargo build --release
```

## Статус публикации

Путь из `docs/en/5-publish/`:

1. **`astra-plugin init-ci`** — сгенерировал `.github/workflows/release.yml`,
   вызывающий переиспользуемый `mihailinl/AstraPlugins/.github/workflows/plugin-release.yml`,
   закреплённый по коммиту тега `plugin-release/v1`.
   - `init-ci` в v0.2.0 CLI закрепляет SHA **объекта аннотированного тега**, а
     не коммита, на который он указывает — GitHub отказывается резолвить такой
     `uses:` («workflow was not found»). Исправлено вручную: SHA заменён на
     результат `git rev-parse plugin-release/v1^{}` (дереференс тега). Если
     `init-ci` перегенерирует файл заново, это может повториться — проверяйте
     первый прогон CI.
2. **Тег `v0.1.0` → CI** — [прогон](https://github.com/Rel0d1x/whisper-stt-plus/actions) собрал
   `linux-x64` и `windows-x64`, заматчил версию тега с `plugin.toml`, аттестовал
   бандлы (GitHub build attestation) и опубликовал
   [релиз](https://github.com/Rel0d1x/whisper-stt-plus/releases/tag/v0.1.0) с
   `SHA256SUMS.txt` и `.sigstore.jsonl`.
3. **`get-listed`** (регистрация в каталоге Astra) — **не выполнено**. По докам
   это разовая ручная заявка (`astra-plugin publish` открывает предзаполненный
   issue в [mihailinl/astra-registry](https://github.com/mihailinl/astra-registry)
   с подтверждением, что вы владеете репозиторием) — сознательно оставлено на
   усмотрение владельца аккаунта, а не сделано автоматически. Плюс доки прямо
   говорят, что цепочка доверия каталога пока не заякорена
   (`trust.json` не подписан), так что даже опубликованная запись пока ничем
   не подтверждена сама по себе — реальный путь установки сегодня — Local
   Install/Sideload, см. выше.
