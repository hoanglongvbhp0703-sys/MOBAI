package vn.mirage.mobile

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.RoomDatabase
import androidx.room.Upsert
import kotlinx.coroutines.flow.first
import org.json.JSONObject

private val Context.researchSettings by preferencesDataStore(name = "research_settings")

class Preferences(context: Context) {
    private val dataStore = context.applicationContext.researchSettings
    private val modeKey = stringPreferencesKey("mode")
    private val threadKey = intPreferencesKey("threads")
    private val fallbackKey = booleanPreferencesKey("fallback")

    suspend fun load(): Settings {
        val values = dataStore.data.first()
        return Settings(
            Mode.entries.firstOrNull { it.name == values[modeKey] } ?: Mode.CPU,
            values[threadKey]?.coerceIn(1, 8) ?: 2,
            values[fallbackKey] ?: false,
        )
    }

    suspend fun save(settings: Settings) {
        dataStore.edit {
            it[modeKey] = settings.mode.name
            it[threadKey] = settings.threads
            it[fallbackKey] = settings.fallback
        }
    }
}

@Entity(tableName = "results")
data class StoredResult(
    @PrimaryKey val id: String,
    val kind: String,
    val title: String,
    val summary: String,
    val timestampMs: Long,
    val hasImage: Boolean,
) {
    companion object {
        fun from(record: JSONObject) = StoredResult(
            record.getString("id"), record.getString("kind"), record.getString("title"),
            record.getString("summary"), record.getLong("timestampMs"), record.has("png"),
        )
    }
}

@Dao
interface ResultIndex {
    @Query("SELECT * FROM results ORDER BY timestampMs DESC")
    fun list(): List<StoredResult>

    @Upsert
    fun upsert(record: StoredResult)

    @Query("DELETE FROM results WHERE id = :id")
    fun delete(id: String)
}

@Database(entities = [StoredResult::class], version = 1, exportSchema = false)
abstract class ResearchDatabase : RoomDatabase() {
    abstract fun results(): ResultIndex
}
