# GameState

### *class* GameState

Contains the state of the game including screen buffer, game variables, and world geometry, available information depends on the configuration of the game instance.

#### *property* audio_buffer

#### *property* automap_buffer

#### *property* depth_buffer

#### *property* game_variables

#### *property* labels

#### *property* labels_buffer

#### *property* notifications_buffer

#### *property* number

#### *property* objects

#### *property* screen_buffer

#### *property* sectors

#### *property* tic

**number** - number of the state in the episode.

**tic** - ingame time, 1 tic is 1/35 of second in the game world. Note: added in 1.1.1.

See also:

- [`DoomGame.get_state`](doom_game.md#vizdoom.DoomGame.get_state),
- [examples/python/basic.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/basic.py),
- [examples/python/buffers.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/buffers.py).
- [examples/python/audio_buffer.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/audio_buffer.py).

## Data types used in GameState

### *class* Label

Represents object labels in the game world with associated properties.

#### *property* height

#### *property* object_angle

#### *property* object_category

#### *property* object_id

#### *property* object_name

#### *property* object_pitch

#### *property* object_position_x

#### *property* object_position_y

#### *property* object_position_z

#### *property* object_roll

#### *property* object_velocity_x

#### *property* object_velocity_y

#### *property* object_velocity_z

#### *property* value

#### *property* width

#### *property* x

#### *property* y

**object_id** - unique object ID, if both Labels and Objects information is enabled, this will be the same as **id** in corresponding **Object**.

**object_name** - ingame object name, many different objects can have the same name (e.g. Medikit, Clip, Zombie).

**object_category** - category of the object (e.g. “Monster”, “Weapon”, “Player”). Category “Self” is assigned to current player.

**value** - value that represents this particular object in **labels_buffer**.

**x**, **y**, **width**, **height** - describes bounding box of this particular object in **labels_buffer**. Note: added in 1.1.5. Width and height count pixels, including the rightmost column and bottom row. The box is `labels_buffer[y:y + height, x:x + width]`.

See also:

- [`DoomGame.set_labels_buffer_enabled`](doom_game.md#vizdoom.DoomGame.set_labels_buffer_enabled),
- [examples/python/objects_and_sectors.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/labels_buffer.py).

### *class* Object

Represents objects in the game world with position and other properties.

#### *property* angle

#### *property* category

#### *property* id

#### *property* name

#### *property* pitch

#### *property* position_x

#### *property* position_y

#### *property* position_z

#### *property* roll

#### *property* sector_id

#### *property* velocity_x

#### *property* velocity_y

#### *property* velocity_z

**id** - unique object ID. This is the value referenced by **Label.objectId / object_id**.

**name** - ingame object name, many different objects can have the same name (e.g. Medikit, Clip, Zombie).

**category** - category of the object (e.g. “Monster”, “Weapon”, “Player”). Category “Self” is assigned to current player. Note: added in 1.3.1.

**sector_id** - ID of the sector the object currently belongs to (same as corresponding **Sector.id**). Note: added in 1.3.1.

See also:

- [`DoomGame.set_objects_info_enabled`](doom_game.md#vizdoom.DoomGame.set_sectors_info_enabled),
- [examples/python/objects_and_sectors.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/objects_and_sectors.py).

Note: added in 1.1.8.

### *class* Line

Represents line segments in the game world geometry.

#### *property* is_blocking

#### *property* x1

#### *property* x2

#### *property* y1

#### *property* y2

**x1**, **y1** - position of the line’s first vertex.

**x2**, **y2** - position of the line’s second vertex.

**is_blocking** - is true, if line is a wall that can’t be passed.

See also:

- [examples/python/objects_and_sectors.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/objects_and_sectors.py).

Note: added in 1.1.8.

### *class* Sector

Represents sectors (floor/ceiling areas) in the game world geometry.

#### *property* ceiling_height

#### *property* floor_height

#### *property* id

#### *property* lines

**id** - unique sector ID. This is the value referenced by **Object.sector_id**. Note: added in 1.3.1.

**floor_height** - height of the sector’s floor. Note: before 1.4.0 the value of floorHeight was inverted (negative). The bug was fixed in 1.4.0.

**ceiling_height** - height of the sector’s ceiling.

**lines** - contains list of line segments, that forms sector.

See also:

- [`DoomGame.set_sectors_info_enabled`](doom_game.md#vizdoom.DoomGame.set_sectors_info_enabled),
- [examples/python/objects_and_sectors.py](https://github.com/Farama-Foundation/ViZDoom/tree/main/examples/python/objects_and_sectors.py).

Note: added in 1.1.8.

### *class* ServerState

Contains the state of the multiplayer server.

#### *property* player_count

#### *property* players_afk

#### *property* players_frags

#### *property* players_in_game

#### *property* players_last_action_tic

#### *property* players_last_kill_tic

#### *property* players_names

#### *property* tic

ServerState is the main object returned by [`DoomGame.get_server_state`](doom_game.md#vizdoom.DoomGame.get_server_state) method, and it purpose is to get more information about the state of the multi-player game.

See also:

- [`DoomGame.get_server_state`](doom_game.md#vizdoom.DoomGame.get_server_state).

Note: added in 1.1.6.
