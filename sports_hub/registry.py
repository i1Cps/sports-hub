from sports_hub.environments.sprint_humanoid.env import SprintHumanoid
from sports_hub.environments.sprint_quadruped.env import SprintQuadruped
# from sports_hub.environments.gaps_humanoid.env import GapsHumanoid
# from sports_hub.environments.hurdles_humanoid.env import HurdlesHumanoid
# from sports_hub.environments.fetch_humanoid.env import FetchHumanoid
# from sports_hub.environments.fetch_quadruped.env import FetchQuadruped
# from sports_hub.environments.longjump_humanoid.env import LongJumpHumanoid
# from sports_hub.environments.longjump_quadruped.env import LongJumpQuadruped

from sports_hub.environments.sprint_humanoid.play import SprintHumanoid_Play
from sports_hub.environments.sprint_quadruped.play import SprintQuadruped_Play
# from sports_hub.environments.gaps_humanoid.play import GapsHumanoid_Play
# from sports_hub.environments.hurdles_humanoid.play import HurdlesHumanoid_Play
# from sports_hub.environments.fetch_humanoid.play import FetchHumanoid_Play
# from sports_hub.environments.fetch_quadruped.play import FetchQuadruped_Play
# from sports_hub.environments.longjump_humanoid.play import LongJumpHumanoid_Play
# from sports_hub.environments.longjump_quadruped.play import LongJumpQuadruped_Play

PLAY_ENV_REGISTRY = {
    "sprint_humanoid" : SprintHumanoid_Play,
    "sprint_quadruped": SprintQuadruped_Play,
    # "gaps_humanoid"   : GapsHumanoid_Play,
    # "hurdles_humanoid": HurdlesHumanoid_Play,
    # "fetch_humanoid"  : FetchHumanoid_Play,
    # "fetch_quadruped" : FetchQuadruped_Play,
    # "longjump_humanoid": LongJumpHumanoid_Play,
    # "longjump_quadruped": LongJumpQuadruped_Play,
}
