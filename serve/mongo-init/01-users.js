// Runs once, on the first start of an empty data volume (docker-entrypoint-initdb.d).
// Creates the application accounts on the "rideshare" database. Passwords come from
// the container environment (docker-compose.yml -> .env).

const target = db.getSiblingDB("rideshare");

function must(name) {
  const v = process.env[name];
  if (!v) throw new Error(name + " is not set");
  return v;
}

target.createUser({ user: "loader", pwd: must("MONGO_LOADER_PASSWORD"), roles: [{ role: "readWrite", db: "rideshare" }] });
target.createUser({ user: "dashboard", pwd: must("MONGO_DASHBOARD_PASSWORD"), roles: [{ role: "read", db: "rideshare" }] });
target.createUser({ user: "reader_bj2542", pwd: must("MONGO_READER_BJ2542_PASSWORD"), roles: [{ role: "read", db: "rideshare" }] });
target.createUser({ user: "reader_yl15687", pwd: must("MONGO_READER_YL15687_PASSWORD"), roles: [{ role: "read", db: "rideshare" }] });

// A marker so the dashboard has something to read before the loader runs.
target.meta.insertOne({ _id: "init", created_at: new Date(), note: "users created; collections are loaded by loader/load_mongo.py" });
