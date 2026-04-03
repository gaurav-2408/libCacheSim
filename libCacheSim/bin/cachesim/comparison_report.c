#include "comparison_report.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libCacheSim/logging.h"
#include "utils/include/mysys.h"

#define RAW_HEADER                                                            \
  "trace_path,cache_name,model,cache_size,n_req,miss_ratio,byte_miss_ratio," \
  "runtime_sec,throughput_mqps\n"
#define SIDE_BY_SIDE_HEADER                                                   \
  "trace_path,cache_name,cache_size,n_req,"                                   \
  "lightgbm_miss_ratio,xgboost_miss_ratio,miss_ratio_delta,"                  \
  "lightgbm_byte_miss_ratio,xgboost_byte_miss_ratio,byte_miss_ratio_delta,"   \
  "lightgbm_runtime_sec,xgboost_runtime_sec,runtime_ratio_xgboost_vs_lightgbm," \
  "lightgbm_throughput_mqps,xgboost_throughput_mqps,throughput_delta_mqps\n"

typedef struct {
  char trace_path[512];
  char cache_name[256];
  char base_cache_name[256];
  char model[64];
  uint64_t cache_size;
  uint64_t n_req;
  double miss_ratio;
  double byte_miss_ratio;
  double runtime_sec;
  double throughput_mqps;
} comparison_row_t;

typedef struct {
  comparison_row_t *rows;
  size_t size;
  size_t capacity;
} comparison_row_vec_t;

typedef struct {
  char trace_path[512];
  char base_cache_name[256];
  uint64_t cache_size;
  uint64_t n_req;
  bool has_lightgbm;
  bool has_xgboost;
  comparison_row_t lightgbm;
  comparison_row_t xgboost;
} side_by_side_entry_t;

typedef struct {
  side_by_side_entry_t *entries;
  size_t size;
  size_t capacity;
} side_by_side_vec_t;

static int is_three_lcache(const char *cache_name) {
  return strncmp(cache_name, "ThreeLCache", strlen("ThreeLCache")) == 0;
}

static const char *extract_model_name(const char *cache_name) {
  const char *suffix = strrchr(cache_name, '-');
  return suffix == NULL ? "unknown" : suffix + 1;
}

static void ensure_parent_dir(const char *path) {
  char temp[1024];
  char *output_dir = NULL;

  snprintf(temp, sizeof(temp), "%s", path);
  output_dir = rindex(temp, '/');
  if (output_dir != NULL) {
    *output_dir = '\0';
    create_dir(temp);
  }
}

static void ensure_row_capacity(comparison_row_vec_t *rows) {
  if (rows->size < rows->capacity) {
    return;
  }
  size_t new_capacity = rows->capacity == 0 ? 8 : rows->capacity * 2;
  comparison_row_t *new_rows =
      (comparison_row_t *)realloc(rows->rows, new_capacity * sizeof(*new_rows));
  if (new_rows == NULL) {
    ERROR("cannot allocate comparison rows\n");
  }
  rows->rows = new_rows;
  rows->capacity = new_capacity;
}

static void ensure_side_by_side_capacity(side_by_side_vec_t *entries) {
  if (entries->size < entries->capacity) {
    return;
  }
  size_t new_capacity = entries->capacity == 0 ? 8 : entries->capacity * 2;
  side_by_side_entry_t *new_entries = (side_by_side_entry_t *)realloc(
      entries->entries, new_capacity * sizeof(*new_entries));
  if (new_entries == NULL) {
    ERROR("cannot allocate side-by-side entries\n");
  }
  entries->entries = new_entries;
  entries->capacity = new_capacity;
}

static void fill_base_cache_name(comparison_row_t *row) {
  size_t cache_name_len = strlen(row->cache_name);
  size_t model_len = strlen(row->model);
  snprintf(row->base_cache_name, sizeof(row->base_cache_name), "%s",
           row->cache_name);
  if (cache_name_len > model_len + 1 &&
      strcmp(row->cache_name + cache_name_len - model_len, row->model) == 0 &&
      row->cache_name[cache_name_len - model_len - 1] == '-') {
    row->base_cache_name[cache_name_len - model_len - 1] = '\0';
  }
}

static bool parse_comparison_line(const char *line, comparison_row_t *row) {
  int matched = sscanf(line,
                       "\"%511[^\"]\",\"%255[^\"]\",%63[^,],%" SCNu64
                       ",%" SCNu64 ",%lf,%lf,%lf,%lf",
                       row->trace_path, row->cache_name, row->model,
                       &row->cache_size, &row->n_req, &row->miss_ratio,
                       &row->byte_miss_ratio, &row->runtime_sec,
                       &row->throughput_mqps);
  if (matched == 9) {
    if (row->runtime_sec < 0.0) {
      row->runtime_sec = NAN;
    }
    if (row->throughput_mqps < 0.0) {
      row->throughput_mqps = NAN;
    }
    fill_base_cache_name(row);
    return true;
  }

  row->runtime_sec = NAN;
  row->throughput_mqps = NAN;
  matched = sscanf(line,
                   "\"%511[^\"]\",\"%255[^\"]\",%63[^,],%" SCNu64 ",%" SCNu64
                   ",%lf,%lf",
                   row->trace_path, row->cache_name, row->model, &row->cache_size,
                   &row->n_req, &row->miss_ratio, &row->byte_miss_ratio);
  if (matched == 7) {
    fill_base_cache_name(row);
    return true;
  }

  return false;
}

static void load_existing_rows(const char *raw_path, comparison_row_vec_t *rows) {
  FILE *raw_file = fopen(raw_path, "r");
  if (raw_file == NULL) {
    if (errno == ENOENT) {
      return;
    }
    ERROR("cannot open comparison file %s %s\n", raw_path, strerror(errno));
  }

  char line[2048];
  while (fgets(line, sizeof(line), raw_file) != NULL) {
    comparison_row_t row;
    if (strncmp(line, "trace_path,", strlen("trace_path,")) == 0) {
      continue;
    }
    if (!parse_comparison_line(line, &row)) {
      continue;
    }
    ensure_row_capacity(rows);
    rows->rows[rows->size++] = row;
  }

  fclose(raw_file);
}

static void rewrite_raw_file(const char *raw_path, const comparison_row_vec_t *rows) {
  ensure_parent_dir(raw_path);
  FILE *raw_file = fopen(raw_path, "w");
  if (raw_file == NULL) {
    ERROR("cannot rewrite comparison file %s %s\n", raw_path, strerror(errno));
  }

  fputs(RAW_HEADER, raw_file);
  for (size_t i = 0; i < rows->size; ++i) {
    const comparison_row_t *row = &rows->rows[i];
    fprintf(raw_file,
            "\"%s\",\"%s\",%s,%" PRIu64 ",%" PRIu64 ",%.6f,%.6f,%.6f,%.6f\n",
            row->trace_path, row->cache_name, row->model, row->cache_size,
            row->n_req, row->miss_ratio, row->byte_miss_ratio, row->runtime_sec,
            row->throughput_mqps);
  }
  fclose(raw_file);
}

static side_by_side_entry_t *find_or_add_entry(side_by_side_vec_t *entries,
                                               const comparison_row_t *row) {
  for (size_t i = 0; i < entries->size; ++i) {
    side_by_side_entry_t *entry = &entries->entries[i];
    if (strcmp(entry->trace_path, row->trace_path) == 0 &&
        strcmp(entry->base_cache_name, row->base_cache_name) == 0 &&
        entry->cache_size == row->cache_size && entry->n_req == row->n_req) {
      return entry;
    }
  }

  ensure_side_by_side_capacity(entries);
  side_by_side_entry_t *entry = &entries->entries[entries->size++];
  memset(entry, 0, sizeof(*entry));
  snprintf(entry->trace_path, sizeof(entry->trace_path), "%s", row->trace_path);
  snprintf(entry->base_cache_name, sizeof(entry->base_cache_name), "%s",
           row->base_cache_name);
  entry->cache_size = row->cache_size;
  entry->n_req = row->n_req;
  return entry;
}

static void build_side_by_side_rows(const comparison_row_vec_t *rows,
                                    side_by_side_vec_t *entries) {
  for (size_t i = 0; i < rows->size; ++i) {
    const comparison_row_t *row = &rows->rows[i];
    side_by_side_entry_t *entry = find_or_add_entry(entries, row);
    if (strcmp(row->model, "lightgbm") == 0) {
      entry->lightgbm = *row;
      entry->has_lightgbm = true;
    } else if (strcmp(row->model, "xgboost") == 0) {
      entry->xgboost = *row;
      entry->has_xgboost = true;
    }
  }
}

static void write_metric_or_blank(FILE *file, double value) {
  if (isnan(value)) {
    fprintf(file, ",");
  } else {
    fprintf(file, ",%.6f", value);
  }
}

static void rewrite_side_by_side_file(const char *side_path,
                                      const side_by_side_vec_t *entries) {
  ensure_parent_dir(side_path);
  FILE *side_file = fopen(side_path, "w");
  if (side_file == NULL) {
    ERROR("cannot rewrite side-by-side file %s %s\n", side_path,
          strerror(errno));
  }

  fputs(SIDE_BY_SIDE_HEADER, side_file);
  for (size_t i = 0; i < entries->size; ++i) {
    const side_by_side_entry_t *entry = &entries->entries[i];
    fprintf(side_file, "\"%s\",\"%s\",%" PRIu64 ",%" PRIu64, entry->trace_path,
            entry->base_cache_name, entry->cache_size, entry->n_req);

    write_metric_or_blank(side_file,
                          entry->has_lightgbm ? entry->lightgbm.miss_ratio : NAN);
    write_metric_or_blank(side_file,
                          entry->has_xgboost ? entry->xgboost.miss_ratio : NAN);
    write_metric_or_blank(
        side_file,
        entry->has_lightgbm && entry->has_xgboost
            ? entry->xgboost.miss_ratio - entry->lightgbm.miss_ratio
            : NAN);

    write_metric_or_blank(
        side_file, entry->has_lightgbm ? entry->lightgbm.byte_miss_ratio : NAN);
    write_metric_or_blank(
        side_file, entry->has_xgboost ? entry->xgboost.byte_miss_ratio : NAN);
    write_metric_or_blank(
        side_file,
        entry->has_lightgbm && entry->has_xgboost
            ? entry->xgboost.byte_miss_ratio - entry->lightgbm.byte_miss_ratio
            : NAN);

    write_metric_or_blank(side_file,
                          entry->has_lightgbm ? entry->lightgbm.runtime_sec : NAN);
    write_metric_or_blank(side_file,
                          entry->has_xgboost ? entry->xgboost.runtime_sec : NAN);
    write_metric_or_blank(
        side_file,
        entry->has_lightgbm && entry->has_xgboost &&
                !isnan(entry->lightgbm.runtime_sec) &&
                !isnan(entry->xgboost.runtime_sec) &&
                entry->lightgbm.runtime_sec > 0.0 &&
                entry->xgboost.runtime_sec > 0.0
            ? entry->xgboost.runtime_sec / entry->lightgbm.runtime_sec
            : NAN);

    write_metric_or_blank(
        side_file,
        entry->has_lightgbm ? entry->lightgbm.throughput_mqps : NAN);
    write_metric_or_blank(
        side_file,
        entry->has_xgboost ? entry->xgboost.throughput_mqps : NAN);
    write_metric_or_blank(
        side_file,
        entry->has_lightgbm && entry->has_xgboost &&
                !isnan(entry->lightgbm.throughput_mqps) &&
                !isnan(entry->xgboost.throughput_mqps)
            ? entry->xgboost.throughput_mqps - entry->lightgbm.throughput_mqps
            : NAN);
    fprintf(side_file, "\n");
  }

  fclose(side_file);
}

void append_three_lcache_comparison(const char *ofilepath, const char *trace_path,
                                    const char *cache_name, uint64_t cache_size,
                                    uint64_t n_req, uint64_t n_req_byte,
                                    uint64_t n_miss, uint64_t n_miss_byte,
                                    double runtime_sec,
                                    double throughput_mqps) {
  comparison_row_vec_t rows = {0};
  side_by_side_vec_t entries = {0};
  comparison_row_t row;
  char raw_path[1024];
  char side_path[1024];

  (void)n_req_byte;
  (void)n_miss_byte;

  if (!is_three_lcache(cache_name)) {
    return;
  }

  snprintf(raw_path, sizeof(raw_path), "%s.3lcache-comparison.csv", ofilepath);
  snprintf(side_path, sizeof(side_path), "%s.3lcache-side-by-side.csv",
           ofilepath);

  load_existing_rows(raw_path, &rows);

  memset(&row, 0, sizeof(row));
  snprintf(row.trace_path, sizeof(row.trace_path), "%s", trace_path);
  snprintf(row.cache_name, sizeof(row.cache_name), "%s", cache_name);
  snprintf(row.model, sizeof(row.model), "%s", extract_model_name(cache_name));
  row.cache_size = cache_size;
  row.n_req = n_req;
  row.miss_ratio = n_req == 0 ? 0.0 : (double)n_miss / (double)n_req;
  row.byte_miss_ratio =
      n_req_byte == 0 ? 0.0 : (double)n_miss_byte / (double)n_req_byte;
  row.runtime_sec = runtime_sec;
  row.throughput_mqps = throughput_mqps;
  fill_base_cache_name(&row);

  ensure_row_capacity(&rows);
  rows.rows[rows.size++] = row;

  rewrite_raw_file(raw_path, &rows);
  build_side_by_side_rows(&rows, &entries);
  rewrite_side_by_side_file(side_path, &entries);

  free(rows.rows);
  free(entries.entries);
}
