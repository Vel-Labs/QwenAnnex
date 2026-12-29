#include "mtmd-helper.h"
#include "ggml-backend.h"
#include <string>
#include <memory>
#include <algorithm>

// Handles belong to one composite model for its entire lifetime.
struct Native {
    llama_model *language = nullptr;
    llama_context *context = nullptr;
    mtmd_context *vision = nullptr;
    ~Native() {
        if (vision) mtmd_free(vision);
        if (context) llama_free(context);
        if (language) llama_model_free(language);
    }
};
extern "C" Native *open_native(const char *language, const char *vision) {
    ggml_backend_load_all();
    auto native = std::make_unique<Native>();
    auto weights = llama_model_default_params();
    weights.n_gpu_layers = 0;
    native->language = llama_model_load_from_file(language, weights);
    if (!native->language) return nullptr;
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 64;
    params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 6;
    native->context = llama_init_from_model(native->language, params);
    if (!native->context) return nullptr;
    auto projector = mtmd_context_params_default();
    projector.use_gpu = projector.warmup = false;
    projector.n_threads = 6;
    native->vision = mtmd_init_from_file(vision, native->language, projector);
    return native->vision ? native.release() : nullptr;
}
extern "C" int vocab_size(Native *m) {
    return llama_vocab_n_tokens(llama_model_get_vocab(m->language));
}
extern "C" void close_native(Native *m) { delete m; }
extern "C" int prefill(Native *m, unsigned char *rgb, int w, int h, float *logits) {
    auto bitmap = mtmd_bitmap_init(w,h,rgb);
    const mtmd_bitmap *images[] = {bitmap};
    auto chunks = mtmd_input_chunks_init();
    std::string text = std::string("<|im_start|>user\n") + mtmd_get_marker(m->vision)
        + "Describe this scene.<|im_end|>\n<|im_start|>assistant\n";
    mtmd_input_text prompt{text.c_str(),text.size(),false,true};
    int result = -1;
    if (mtmd_tokenize(m->vision,chunks,&prompt,images,1) == 0) {
        int image_tokens = 0;
        for (size_t i=0;i<mtmd_input_chunks_size(chunks);++i) {
            auto chunk = mtmd_input_chunks_get(chunks,i);
            if (mtmd_input_chunk_get_tokens_image(chunk))
                image_tokens += mtmd_input_chunk_get_n_tokens(chunk);
        }
        llama_pos end = 0;
        if (image_tokens && mtmd_helper_eval_chunks(m->vision,m->context,chunks,0,0,64,true,&end)==0) {
            auto last = llama_get_logits_ith(m->context,-1);
            if (last) {
                std::copy_n(last,vocab_size(m),logits);
                result = image_tokens;
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    return result;
}
