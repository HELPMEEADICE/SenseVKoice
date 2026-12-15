#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* UTF-8 paths. Returns JSON transcript or {"error":...}. Release once with svk_free. */
char *svk_transcribe(const char *model_dir, const char *wav);
void svk_free(char *result);
#ifdef __cplusplus
}
#endif
