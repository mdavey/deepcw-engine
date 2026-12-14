#ifndef DC_DECODER_H
#define DC_DECODER_H

#include "deepcw.h"

#include <stdio.h>

/* Internal helper used by the CLI's --model-info option. */
void dc_decoder_print_model_info(const deepcw_decoder *dec, FILE *out);

#endif
