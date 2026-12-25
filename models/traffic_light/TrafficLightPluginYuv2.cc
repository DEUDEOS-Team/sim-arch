#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/components/Visual.hh>
#include <gz/transport/Node.hh>
#include <gz/math/Pose3.hh>
#include <sdf/sdf.hh>

#include <gz/msgs/stringmsg.pb.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>

using namespace gz;
using namespace sim;
using namespace systems;

enum class Phase { GREEN, YELLOW, RED, RED_YELLOW };

class TrafficLightPluginYuv2
    : public System,
      public ISystemConfigure,
      public ISystemPreUpdate
{
public:
  void Configure(const Entity &_entity,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 EntityComponentManager &_ecm,
                 EventManager &) override
  {
    this->model = Model(_entity);
    const std::string modelName = this->model.Name(_ecm);

    if (_sdf) {
      if (_sdf->HasElement("green_duration"))
        this->greenDuration = std::chrono::seconds(
            std::max(1, _sdf->Get<int>("green_duration")));
      if (_sdf->HasElement("yellow_duration"))
        this->yellowDuration = std::chrono::seconds(
            std::max(1, _sdf->Get<int>("yellow_duration")));
      if (_sdf->HasElement("red_duration"))
        this->redDuration = std::chrono::seconds(
            std::max(1, _sdf->Get<int>("red_duration")));
      if (_sdf->HasElement("red_yellow_duration"))
        this->redYellowDuration = std::chrono::seconds(
            std::max(1, _sdf->Get<int>("red_yellow_duration")));
      if (_sdf->HasElement("topic"))
        this->topicName = _sdf->Get<std::string>("topic");
      if (_sdf->HasElement("initial_phase")) {
        const std::string p = _sdf->Get<std::string>("initial_phase");
        if (p == "YELLOW") this->phase = Phase::YELLOW;
        else if (p == "RED") this->phase = Phase::RED;
        else if (p == "RED_YELLOW") this->phase = Phase::RED_YELLOW;
        else this->phase = Phase::GREEN;
      }
    }

    if (this->topicName.empty()) {
      const std::string safeName = modelName.empty() ? "traffic_light" : modelName;
      this->topicName = "/model/" + safeName + "/traffic_light/state";
    }

    this->node = std::make_unique<transport::Node>();
    this->pub = this->node->Advertise<msgs::StringMsg>(this->topicName);

    gzmsg << "[TrafficLightPluginYuv2] model=" << modelName
          << " topic=" << this->topicName
          << " durations(G/Y/R/RY)="
          << this->greenDuration.count() << "/"
          << this->yellowDuration.count() << "/"
          << this->redDuration.count() << "/"
          << this->redYellowDuration.count() << "s\n";
  }

  void PreUpdate(const UpdateInfo &_info,
                 EntityComponentManager &_ecm) override
  {
    if (_info.paused) return;

    if (this->linkEntity == kNullEntity) {
      this->linkEntity = this->model.LinkByName(_ecm, "link");
      if (this->linkEntity == kNullEntity) return;
    }

    if (!this->visualsFound) {
      FindVisuals(_ecm);
      if (this->redVis == kNullEntity ||
          this->yellowVis == kNullEntity ||
          this->greenVis == kNullEntity) {
        return;
      }
      this->visualsFound = true;
      this->phaseStartSimTime = _info.simTime;
      this->ApplyLampPoses(_ecm);
      this->PublishState();
    }

    auto elapsed = _info.simTime - this->phaseStartSimTime;
    bool advance = false;

    switch (this->phase)
    {
      case Phase::GREEN:
        if (elapsed >= this->greenDuration)     { advance = true; this->phase = Phase::YELLOW; }
        break;
      case Phase::YELLOW:
        if (elapsed >= this->yellowDuration)    { advance = true; this->phase = Phase::RED; }
        break;
      case Phase::RED:
        if (elapsed >= this->redDuration)       { advance = true; this->phase = Phase::RED_YELLOW; }
        break;
      case Phase::RED_YELLOW:
        if (elapsed >= this->redYellowDuration) { advance = true; this->phase = Phase::GREEN; }
        break;
    }

    if (advance)
    {
      this->phaseStartSimTime = _info.simTime;
      this->ApplyLampPoses(_ecm);
      this->PublishState();
    }
  }

private:
  static constexpr double kLampX = -0.001123;
  static constexpr double kLampY = -0.086;
  static constexpr double kRedZ = 2.652486;
  static constexpr double kYellowZ = 2.398;
  static constexpr double kGreenZ = 2.145;
  static constexpr double kHiddenLocalZ = -10.0;

  void FindVisuals(EntityComponentManager &_ecm)
  {
    _ecm.Each<components::Visual, components::Name, components::ParentEntity>(
        [&](const Entity &_entity,
            const components::Visual *,
            const components::Name *_name,
            const components::ParentEntity *_parent) -> bool
        {
          if (_parent->Data() == this->linkEntity) {
            const std::string &nameStr = _name->Data();
            if (nameStr == "red_on") this->redVis = _entity;
            else if (nameStr == "yellow_on") this->yellowVis = _entity;
            else if (nameStr == "green_on") this->greenVis = _entity;
          }
          return true;
        });
  }

  void SetVisualPose(EntityComponentManager &_ecm,
                     Entity _visEntity,
                     double _localZ,
                     bool _isOn)
  {
    if (_visEntity == kNullEntity) return;
    const math::Pose3d targetPose(
        kLampX, kLampY, _isOn ? _localZ : kHiddenLocalZ, 0.0, 0.0, 0.0);
    auto *poseComp = _ecm.Component<components::Pose>(_visEntity);
    if (!poseComp) {
      _ecm.CreateComponent(_visEntity, components::Pose(targetPose));
    } else {
      *poseComp = components::Pose(targetPose);
      _ecm.SetChanged(_visEntity, components::Pose::typeId, ComponentState::OneTimeChange);
    }
  }

  void ApplyLampPoses(EntityComponentManager &_ecm)
  {
    bool redOn = false, yellowOn = false, greenOn = false;
    switch (this->phase)
    {
      case Phase::GREEN:      redOn = false; yellowOn = false; greenOn = true;  break;
      case Phase::YELLOW:     redOn = false; yellowOn = true;  greenOn = false; break;
      case Phase::RED:        redOn = true;  yellowOn = false; greenOn = false; break;
      case Phase::RED_YELLOW: redOn = true;  yellowOn = true;  greenOn = false; break;
    }

    SetVisualPose(_ecm, this->redVis, kRedZ, redOn);
    SetVisualPose(_ecm, this->yellowVis, kYellowZ, yellowOn);
    SetVisualPose(_ecm, this->greenVis, kGreenZ, greenOn);
  }

  void PublishState()
  {
    msgs::StringMsg msg;
    switch (this->phase)
    {
      case Phase::GREEN:      msg.set_data("GREEN");      break;
      case Phase::YELLOW:     msg.set_data("YELLOW");     break;
      case Phase::RED:        msg.set_data("RED");        break;
      case Phase::RED_YELLOW: msg.set_data("RED_YELLOW"); break;
    }
    this->pub.Publish(msg);
  }

  Model model{kNullEntity};
  Entity linkEntity{kNullEntity};
  Entity redVis{kNullEntity};
  Entity yellowVis{kNullEntity};
  Entity greenVis{kNullEntity};
  bool visualsFound{false};

  Phase phase{Phase::GREEN};
  std::chrono::steady_clock::duration phaseStartSimTime{0};

  std::chrono::seconds greenDuration{15};
  std::chrono::seconds yellowDuration{3};
  std::chrono::seconds redDuration{10};
  std::chrono::seconds redYellowDuration{3};

  std::string topicName;
  std::unique_ptr<transport::Node> node;
  transport::Node::Publisher pub;
};

GZ_ADD_PLUGIN(TrafficLightPluginYuv2,
              gz::sim::System,
              gz::sim::ISystemConfigure,
              gz::sim::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(TrafficLightPluginYuv2, "gz::sim::systems::TrafficLightPlugin")
