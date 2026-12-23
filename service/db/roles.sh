#!/bin/sh
# Runs once, on the first start of an empty Postgres volume.
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v app="$CADENCE_APP_ROLE" -v password="$CADENCE_APP_PASSWORD" <<'SQL'
create role :"app" login password :'password' nosuperuser nobypassrls nocreatedb nocreaterole;
SQL
