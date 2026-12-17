/* Reloads the values of a matrix whose pattern PaStiX already knows.
 *
 * pastix_task_numfact() rebuilds PaStiX's internal copy of the matrix (the
 * "bcsc") on every call: it permutes the pattern and sorts each column again,
 * on one thread, though only the values changed. SLIM factorizes the same
 * pattern once per iteration. This records where each value of the matrix
 * lands in that copy, so that later factorizations write it there directly.
 *
 * Compiled into PaStiX itself (see CMakeLists.txt), for its private headers. */
#include "common.h"
#include <spm.h>
#include "bcsc/bcsc.h"

static pastix_int_t stored_values( const pastix_bcsc_t *bcsc )
{
    const bcsc_cblk_t *last = bcsc->cscftab + bcsc->cscfnbr - 1;
    return ( bcsc->cscfnbr > 0 ) ? last->coltab[last->colnbr] : 0;
}

/* Builds the internal copy of `spm` (one process, symmetric, double) and
 * returns, for each of its *count values, the index of that value in
 * spm->values. The copy holds no usable values until vc_pastix_load_values().
 * The caller frees the result; NULL on failure. */
pastix_int_t *
vc_pastix_value_sources( pastix_data_t *pastix_data, spmatrix_t *spm, pastix_int_t *count )
{
    double       *values  = spm->values;
    double       *indexes = malloc( spm->nnz * sizeof(double) );
    pastix_int_t *sources = NULL;
    pastix_int_t  i;

    *count = 0;
    if ( indexes == NULL ) {
        return NULL;
    }
    /* Let PaStiX place the indexes themselves; a double holds them exactly. */
    for ( i = 0; i < spm->nnz; i++ ) {
        indexes[i] = (double)i;
    }
    spm->values = indexes;
    if ( pastix_subtask_spm2bcsc( pastix_data, spm ) == PASTIX_SUCCESS ) {
        const double *placed = pastix_data->bcsc->Lvalues;

        *count  = stored_values( pastix_data->bcsc );
        sources = malloc( *count * sizeof(pastix_int_t) );
        for ( i = 0; ( sources != NULL ) && ( i < *count ); i++ ) {
            sources[i] = (pastix_int_t)placed[i];
        }
    }
    spm->values = values;
    free( indexes );
    return sources;
}

/* Where to write the values, after the norm PaStiX scales its pivot threshold
 * with is brought up to date. The caller fills the array, which has the
 * length vc_pastix_value_sources() reported, before pastix_subtask_bcsc2ctab(). */
double *
vc_pastix_load_values( pastix_data_t *pastix_data, const spmatrix_t *spm )
{
    pastix_data->dparm[DPARM_A_NORM] = spmNorm( SpmFrobeniusNorm, spm );
    return pastix_data->bcsc->Lvalues;
}
