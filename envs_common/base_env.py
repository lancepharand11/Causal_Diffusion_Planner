from abc import ABC, abstractmethod
import pymunk
import skills.types


class GeneralistBaseEnv(ABC):
    """
    defines the universal observation representation to be used across envs (occupancy maps, RGB, attribute dict)
    """
    # TODO: tune the max env size 
    ENV_MIN_SIZE = 5.0  # m
    ENV_MAX_SIZE = 30.0  # m 
    MAX_MOVABLE_OBJECTS = 30 

    VALID_TYPES = {skills.types.BoxType, skills.types.CorridorType, 
                   skills.types.RegionType, skills.types.RobotType, skills.types.WallType}

    def __init__(self):
        super().__init__()

        self._robot = None  # set by some register robot method
        self._robot_dims = None
        
        # NOTE: different from attribute dict
        # object_id -> {pymunk body ref, metadata}
        self.static_objects = dict()  
        self.movable_objects = dict()

        self.attribute_dict = None


    def register_robot(self, body: pymunk.Body, dims):
        """
        registers the pymunk robot
        dims: robot dimensions (e.g. radius for circle, (width, height) for rect)
        """
        self._robot = body
        self._robot_dims = dims
    

    def register_object(self, object_id, object_type, body: pymunk.Body, movable : bool, color, dims):
        """
        ! IMP: object_type is a class, NOT an instance 
        registers the object in pymunk and adds 
        """
        if object_type not in self.VALID_TYPES:
            raise TypeError("Invalid object type")

        if len(self.movable_objects) >= self.MAX_MOVABLE_OBJECTS:
            raise ValueError("Exceeded max objects allowed in the env")

        # check if object_id in use already
        if object_id in self.movable_objects or object_id in self.static_objects:
            raise ValueError("object_id already being used")

        if movable:
            self.movable_objects[object_id] = {'type': object_type, 'body': body, 'color': color, 'dims': dims, 'location': body.position, 'angle': body.angle}
        else:
            self.static_objects[object_id] = {'type': object_type, 'body': body, 'color': color, 'dims': dims, 'location': body.position, 'angle': body.angle}


    def build_attribute_dict(self, goal_regions : dict):
        """ 
        ! IMP: need to call register robot AND register_object on all objs in the env first
        Builds dict based on user-specified info for each object in the env
        - in sim: object_ids are random and not too significant 
        - in real: AprilTags will point to an object_id in the dict
        ex: object_id -> {type, movable_or_not, color, dims, etc.}
        
        goal_regions dict: "RegionName" -> {type, color, dims, etc.}
        """
        self.attribute_dict = dict()

        self.attribute_dict["robot"] = {'type': skills.types.RobotType,
                                        'movable': True,
                                        'color': "Front of robot is red and Backside is blue",
                                        'dims': self._robot_dims,
                                        'centroid_location': self._robot.position,
                                        'angle': self._robot.angle
                                        }

        for key in self.static_objects.keys():
            self.attribute_dict[key] = {'type': self.static_objects[key]["type"], 
                                        'movable': False, 
                                        'color': self.static_objects[key]["color"],
                                        'dims': self.static_objects[key]["dims"],
                                        'centroid_location': self.static_objects[key]["location"],
                                        'angle': self.static_objects[key]["angle"],
                                        }
        
        for key in self.movable_objects.keys():
            self.attribute_dict[key] = {'type': self.movable_objects[key]["type"], 
                                        'movable': True, 
                                        'color': self.movable_objects[key]["color"],
                                        'dims': self.movable_objects[key]["dims"],
                                        'centroid_location': self.movable_objects[key]["location"],
                                        'angle': self.movable_objects[key]["angle"],
                                        }
            
        for key in goal_regions.keys():
            region = goal_regions[key]
            self.attribute_dict[key] = {'type': region['type'],
                                        'movable': False,
                                        'color': region['color'],
                                        'dims': region['dims'],
                                        'centroid_location': region['location'],
                                        'angle': None
                                        }


    def _in_contact_w_robot(self, obj_body: pymunk.Body) -> bool:
        """
        Helper for checking what the robot is in contact with 
        """
        in_contact = [False]

        def check(arbiter: pymunk.Arbiter):
            for shape in arbiter.shapes:
                if shape.body == obj_body:
                    in_contact[0] = True

        self._robot.each_arbiter(check)
        return in_contact[0]


    def get_world_state(self):
        """
        ! IMP: need to register robot and objs in the env first
        Returns the state of robot and objects in the sim
        """
        state = dict()
        state["robot"] = {'position': self._robot.position, 
                          'angle': self._robot.angle,
                          'velo': self._robot.velocity}
        
        for obj in self.movable_objects.keys():
            body : pymunk.Body = self.movable_objects[obj]["body"]
            state[obj] = {'position': body.position,
                          'angle': body.angle,
                          'velo': body.velocity,
                          'movable': True,
                          'in_contact_with_robot': self._in_contact_w_robot(body)
                          }

        for obj in self.static_objects.keys():
            body : pymunk.Body = self.static_objects[obj]["body"]
            state[obj] = {'position': body.position,
                          'angle': body.angle,
                          'movable': False,
                          }
        
        return state
    
    def _clear_registries(self):
        self.movable_objects.clear()
        self.static_objects.clear()
        self._robot = None
        self._robot_dims = None
        self.attribute_dict = None

    # Abstract methods
    @abstractmethod
    def reset(self, seed=None, options=None): ...

    @abstractmethod
    def step(self, action): ...
